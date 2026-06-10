"""Load accepted teachers as a frozen ``TeacherBank`` for student distillation.

Compared with the mjlab version, the Isaac Lab port:

- Uses USD paths (one per teacher) instead of MJCF XML.
- Reconstructs ``SACAgent`` directly from the checkpoint format produced by
  ``training.teacher.train_teacher`` (``actor``, ``critic1``, ``critic2``,
  ``log_alpha`` state dicts).
- Builds the offset-estimation env with ``build_teacher_env_cfg``.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch

from uav_foundation_isaaclab.airframes.spec import AirframeSpec
from uav_foundation_isaaclab.envs.task import TeacherTaskConfig
from uav_foundation_isaaclab.rl.sac import SACAgent, SACConfig
from uav_foundation_isaaclab.training.teacher_checkpoint import restore_teacher_agent


@dataclass
class TeacherEntry:
    variant_id: str
    usd_path: Path
    checkpoint_path: Path
    task_config: TeacherTaskConfig
    teacher_agent: SACAgent
    steady_state_position_offset: torch.Tensor | None = None


@dataclass(frozen=True)
class TeacherBank:
    entries: tuple[TeacherEntry, ...]
    root: Path
    debug_teacher_limit: int | None = None

    @property
    def num_teachers(self) -> int:
        return len(self.entries)


def _freeze_agent(agent: SACAgent) -> None:
    for module_name in ("actor", "critic1", "critic2", "critic1_target", "critic2_target"):
        module = getattr(agent, module_name, None)
        if module is None:
            continue
        if hasattr(module, "eval"):
            module.eval()
        for parameter in module.parameters():
            parameter.requires_grad_(False)


def _restore_agent(
    *,
    obs_dim: int,
    act_dim: int,
    device: torch.device,
    state: dict,
) -> SACAgent:
    agent = restore_teacher_agent(state, device=device, obs_dim=obs_dim, act_dim=act_dim)
    _freeze_agent(agent)
    return agent


def _resolve_usd_path(teacher_dir: Path, manifest: dict[str, str] | None) -> Path:
    """Look up the USD that produced this teacher.

    Resolution order:
    1. ``teacher_dir/usd_path.txt`` (written by train_teacher CLI).
    2. ``manifest`` mapping variant_id -> usd_path.
    3. raise.
    """
    pointer = teacher_dir / "usd_path.txt"
    if pointer.is_file():
        return Path(pointer.read_text().strip())
    if manifest and teacher_dir.name in manifest:
        return Path(manifest[teacher_dir.name])
    raise FileNotFoundError(
        f"cannot resolve USD path for teacher {teacher_dir.name}; "
        f"add usd_path.txt or pass manifest mapping"
    )


def _resolve_checkpoint_path(teacher_dir: Path, checkpoint_filename: str) -> Path | None:
    requested = teacher_dir / checkpoint_filename
    if requested.is_file():
        return requested
    if checkpoint_filename == "best.pt":
        fallback = teacher_dir / "final.pt"
        if fallback.is_file():
            print(f"[distill] warning: {requested} missing; falling back to {fallback}")
            return fallback
    return None


def load_accepted_teacher_bank(
    *,
    root: str | Path,
    device: str | torch.device,
    obs_dim: int,
    act_dim: int,
    debug_teacher_limit: int | None = None,
    manifest: dict[str, str] | None = None,
    checkpoint_filename: str = "best.pt",
    task_config: TeacherTaskConfig | None = None,
) -> TeacherBank:
    if debug_teacher_limit is not None and debug_teacher_limit <= 0:
        raise ValueError(f"debug_teacher_limit must be positive, got {debug_teacher_limit}")
    teacher_root = Path(root)
    if not teacher_root.is_dir():
        raise FileNotFoundError(f"teacher root does not exist: {teacher_root}")

    dev = torch.device(device)
    task_config = task_config or TeacherTaskConfig()

    entries: list[TeacherEntry] = []
    for teacher_dir in sorted(p for p in teacher_root.iterdir() if p.is_dir()):
        ckpt_path = _resolve_checkpoint_path(teacher_dir, checkpoint_filename)
        if ckpt_path is None:
            continue
        usd_path = _resolve_usd_path(teacher_dir, manifest)
        if not usd_path.is_file():
            continue
        state = torch.load(ckpt_path, map_location=dev)
        agent = _restore_agent(obs_dim=obs_dim, act_dim=act_dim, device=dev, state=state)
        entries.append(
            TeacherEntry(
                variant_id=teacher_dir.name,
                usd_path=usd_path.resolve(),
                checkpoint_path=ckpt_path,
                task_config=task_config,
                teacher_agent=agent,
            )
        )
        if debug_teacher_limit is not None and len(entries) >= debug_teacher_limit:
            break
    if not entries:
        raise RuntimeError(f"no teacher checkpoints ({checkpoint_filename}) found under {teacher_root}")
    return TeacherBank(entries=tuple(entries), root=teacher_root, debug_teacher_limit=debug_teacher_limit)


def estimate_steady_state_position_offset(
    entry: TeacherEntry,
    *,
    env_factory: Callable[[], object],
    episodes: int,
    start_step: int,
    end_step: int,
    seed: int,
) -> torch.Tensor:
    """Mean position-relative-to-origin during the steady-state window.

    Supports any ``num_envs >= 1`` from the env. Uses an on-device running
    sum to avoid CPU/GPU round-trips per step.
    """
    samples_sum: torch.Tensor | None = None
    samples_count = 0
    env = env_factory()
    try:
        completed_episodes = 0
        episode_index = 0
        while completed_episodes < episodes:
            observations, _extras = env.reset(seed=seed + episode_index)
            episode_index += 1
            for step_index in range(end_step):
                obs = observations["actor"]
                with torch.no_grad():
                    action = entry.teacher_agent.select_action(obs, deterministic=True)
                observations, _reward, terminated, truncated, _extras = env.step(action)
                if step_index >= start_step:
                    robot = env.scene["robot"]
                    position_rel_origin = robot.data.root_pos_w - env.scene.env_origins
                    s = position_rel_origin.detach().sum(dim=0)
                    samples_sum = s if samples_sum is None else samples_sum + s
                    samples_count += int(position_rel_origin.shape[0])
                done = terminated | truncated
                if done.any():
                    completed_episodes += int(done.sum().item())
                    if completed_episodes >= episodes:
                        break
                    if (~done).any():
                        try:
                            env.reset(env_ids=done.nonzero(as_tuple=False).squeeze(-1))
                        except TypeError:
                            pass
                    else:
                        break
    finally:
        if hasattr(env, "close"):
            env.close()
    if samples_sum is None or samples_count == 0:
        raise RuntimeError(f"no steady-state samples collected for {entry.variant_id}")
    return (samples_sum / samples_count).detach().cpu()


def make_recovery_offset_env_factory(
    entry: TeacherEntry,
    *,
    device: str,
    num_envs: int = 64,
):
    """Returns a factory that builds an Isaac Lab teacher env (recovery only).

    ``num_envs`` is the parallel env count for offset estimation; using >1 is
    free here because all lanes contribute samples.
    """
    from isaaclab.envs import ManagerBasedRLEnv

    from uav_foundation_isaaclab.envs.teacher.env_cfg import build_teacher_env_cfg

    if num_envs <= 0:
        raise ValueError(f"num_envs must be positive, got {num_envs}")
    spec = AirframeSpec.from_usd(entry.usd_path)

    def _factory():
        env_cfg = build_teacher_env_cfg(
            spec, num_envs=num_envs, device=device, task_config=entry.task_config,
        )
        return ManagerBasedRLEnv(cfg=env_cfg)

    return _factory
