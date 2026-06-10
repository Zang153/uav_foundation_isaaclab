"""Student distillation trainer (Isaac Lab port).

Major differences vs mjlab port:

- The env is **created once per teacher and reused across epochs**. mjlab
  re-created envs every epoch (8000+ create/close cycles in the original 11-day
  run); Isaac Sim's startup cost makes that unaffordable, but luckily reuse is
  the natural pattern.
- ``rollout_envs_per_teacher`` defaults to 64 (mjlab hard-coded 1).
- ``StageProgress``/``mjlab_quiet`` removed; use plain ``print`` so the
  output works in any context.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from .checkpoint import save_student_checkpoint, write_student_json
from .config import StudentDistillConfig, validate_student_distill_config
from .dataset import EpochDataset
from .observations import student_obs_from_env
from .rollout import collect_teacher_episodes
from .student_policy import StudentPolicy
from .teacher_bank import (
    TeacherBank,
    estimate_steady_state_position_offset,
    make_recovery_offset_env_factory,
)


@dataclass(frozen=True)
class StudentTrainingResult:
    output_dir: Path
    final_checkpoint: Path
    best_checkpoint: Path
    summary_path: Path
    epochs_completed: int
    num_teachers: int
    best_metrics: dict[str, object]


def _resolve_device(device: str) -> torch.device:
    if device.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _enable_hardware_acceleration() -> None:
    if not torch.cuda.is_available():
        return
    try:
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    except Exception:
        pass


def _build_teacher_env(entry, *, num_envs: int, device: str):
    from isaaclab.envs import ManagerBasedRLEnv

    from uav_foundation_isaaclab.airframes.spec import AirframeSpec
    from uav_foundation_isaaclab.envs.teacher.env_cfg import build_teacher_env_cfg

    spec = AirframeSpec.from_usd(entry.usd_path)
    env_cfg = build_teacher_env_cfg(spec, num_envs=num_envs, device=device, task_config=entry.task_config)
    return ManagerBasedRLEnv(cfg=env_cfg)


def estimate_all_offsets(bank: TeacherBank, *, config: StudentDistillConfig, device: torch.device) -> None:
    offset_envs = config.offset_envs_per_teacher or config.rollout_envs_per_teacher
    for entry_index, entry in enumerate(bank.entries):
        offset = estimate_steady_state_position_offset(
            entry,
            env_factory=make_recovery_offset_env_factory(entry, device=str(device), num_envs=offset_envs),
            episodes=config.eval_episodes_for_offset,
            start_step=config.steady_state_start_step,
            end_step=config.steady_state_end_step,
            seed=config.seed + 100_000 + entry_index,
        )
        entry.steady_state_position_offset = offset


def train_one_epoch_batches(
    *,
    policy: StudentPolicy,
    optimizer: torch.optim.Optimizer,
    dataset: EpochDataset,
    config: StudentDistillConfig,
    device: torch.device,
    epoch: int,
) -> dict[str, float | int]:
    losses: list[float] = []
    for batch in dataset.iter_bptt_batches(
        bptt_len=config.bptt_len,
        batch_size=config.batch_size,
        seed=config.seed + epoch,
    ):
        student_obs = batch.student_obs.to(device)
        teacher_action = batch.teacher_action.to(device)
        reset = batch.reset.to(device)
        pred_action, _hidden = policy.forward_sequence(student_obs, reset)
        if batch.valid is None:
            loss = F.mse_loss(pred_action, teacher_action)
        else:
            valid = batch.valid.to(device)
            diff_sq = (pred_action - teacher_action).pow(2)
            mask = valid.to(diff_sq.dtype).unsqueeze(-1)
            valid_count = mask.sum().clamp_min(1.0) * diff_sq.shape[-1]
            loss = (diff_sq * mask).sum() / valid_count
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), config.grad_clip)
        optimizer.step()
        losses.append(float(loss.item()))
    if not losses:
        raise RuntimeError("no BPTT batches were produced for the epoch")
    return {
        "num_updates": len(losses),
        "imitation_loss_mean": float(np.mean(losses)),
    }


def evaluate_student(*, policy: StudentPolicy, envs: dict, bank: TeacherBank, config: StudentDistillConfig, device: torch.device) -> dict[str, object]:
    actor_was_training = policy.training
    policy.eval()
    completed_returns: list[float] = []
    completed_lengths: list[int] = []
    completed_terminated: list[bool] = []
    try:
        with torch.no_grad():
            for entry_index, entry in enumerate(bank.entries):
                env = envs[entry.variant_id]
                num_envs = int(env.num_envs)
                for episode_index in range(config.eval_episodes_per_teacher):
                    env.reset(seed=config.seed + 500_000 + entry_index * 10_000 + episode_index)
                    hidden = policy.init_hidden(batch_size=num_envs, device=device)
                    episode_return = torch.zeros(num_envs, device=device)
                    episode_length = torch.zeros(num_envs, dtype=torch.long, device=device)
                    alive = torch.ones(num_envs, dtype=torch.bool, device=device)
                    for _ in range(int(entry.task_config.max_episode_steps)):
                        offset = entry.steady_state_position_offset
                        if offset is None:
                            offset = torch.zeros(3, dtype=torch.float32, device=device)
                        student_obs = student_obs_from_env(env, offset).to(device)
                        action, hidden = policy.forward_step(student_obs, hidden)
                        _obs, reward, terminated, truncated, _extras = env.step(action.detach())
                        episode_return = episode_return + reward * alive.to(reward.dtype)
                        episode_length = episode_length + alive.to(episode_length.dtype)
                        done = (terminated | truncated) & alive
                        alive = alive & ~done
                        if not alive.any():
                            break
                    completed_returns.extend(episode_return.tolist())
                    completed_lengths.extend(episode_length.tolist())
                    completed_terminated.extend((episode_length < int(entry.task_config.max_episode_steps)).tolist())
    finally:
        policy.train(actor_was_training)
    return {
        "student_return_mean": float(np.mean(completed_returns)),
        "student_episode_length_mean": float(np.mean(completed_lengths)),
        "student_share_terminated": float(np.mean(completed_terminated)),
        "student_eval_episodes": len(completed_returns),
    }


def train_student(config: StudentDistillConfig, *, bank: TeacherBank) -> StudentTrainingResult:
    """Run distillation. Caller is responsible for booting SimulationApp first
    and constructing ``bank`` (so that ``train_student`` can be invoked from a
    CLI or from a notebook without hitting the boot ordering hazard)."""
    validate_student_distill_config(config)
    device = _resolve_device(config.device)
    _set_seed(config.seed)
    _enable_hardware_acceleration()
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[distill] loaded {bank.num_teachers} teacher(s); estimating steady-state offsets")
    estimate_all_offsets(bank, config=config, device=device)
    print(f"[distill] offsets ready; building student (hidden_dim={config.hidden_dim}) on {device}")

    policy = StudentPolicy(obs_dim=22, act_dim=4, hidden_dim=config.hidden_dim).to(device)
    adam_kwargs: dict[str, object] = {}
    if device.type == "cuda":
        adam_kwargs["fused"] = True
    optimizer = torch.optim.Adam(policy.parameters(), lr=config.lr, **adam_kwargs)
    best_metrics: dict[str, object] = {"student_return_mean": float("-inf")}
    best_checkpoint = output_dir / "best.pt"
    final_checkpoint = output_dir / "final.pt"
    eval_history: list[dict[str, object]] = []

    print(f"[distill] building per-teacher rollout envs (envs/teacher={config.rollout_envs_per_teacher})")
    rollout_envs = {entry.variant_id: _build_teacher_env(entry, num_envs=config.rollout_envs_per_teacher, device=str(device)) for entry in bank.entries}

    print(
        f"[distill] training: epochs={config.total_epochs} teachers={bank.num_teachers} "
        f"episodes/teacher={config.episodes_per_teacher} tf_epochs={config.teacher_forcing_epochs}"
    )

    try:
        for epoch in range(config.total_epochs):
            t0 = time.time()
            teacher_forcing = epoch < config.teacher_forcing_epochs
            dataset = EpochDataset(obs_dim=22, act_dim=4)
            rollout_steps = 0
            for entry_index, entry in enumerate(bank.entries):
                env = rollout_envs[entry.variant_id]
                rollout_metrics = collect_teacher_episodes(
                    base_env=env,
                    entry=entry,
                    student=policy,
                    dataset=dataset,
                    episodes=config.episodes_per_teacher,
                    teacher_forcing=teacher_forcing,
                    seed=config.seed + epoch * 10_000 + entry_index,
                )
                rollout_steps += int(rollout_metrics["steps"])

            train_metrics = train_one_epoch_batches(
                policy=policy,
                optimizer=optimizer,
                dataset=dataset,
                config=config,
                device=device,
                epoch=epoch,
            )
            epoch_metrics: dict[str, object] = {
                "epoch": epoch,
                "teacher_forcing": teacher_forcing,
                "num_teachers": bank.num_teachers,
                "num_episodes": dataset.num_episodes,
                "num_transitions": dataset.num_samples,
                "rollout_steps": rollout_steps,
                **train_metrics,
            }
            if epoch % config.eval_interval_epochs == 0:
                epoch_metrics.update(evaluate_student(policy=policy, envs=rollout_envs, bank=bank, config=config, device=device))
            eval_history.append(epoch_metrics)
            if float(epoch_metrics.get("student_return_mean", float("-inf"))) > float(best_metrics["student_return_mean"]):
                best_metrics = dict(epoch_metrics)
                save_student_checkpoint(
                    best_checkpoint,
                    policy=policy,
                    optimizer_state=optimizer.state_dict(),
                    config=config,
                    epoch=epoch,
                    metrics=best_metrics,
                    num_teachers=bank.num_teachers,
                )

            loss_value = float(epoch_metrics.get("imitation_loss_mean", float("nan")))
            return_value = epoch_metrics.get("student_return_mean")
            return_part = f" return={float(return_value):.1f}" if isinstance(return_value, (int, float)) else ""
            best_return = float(best_metrics["student_return_mean"])
            best_part = f" best={best_return:.1f}" if best_return > float("-inf") else ""
            tf_part = " tf" if teacher_forcing else ""
            print(
                f"[distill] epoch={epoch:>4d}{tf_part} loss={loss_value:.4f} "
                f"ep={dataset.num_episodes} samples={dataset.num_samples}"
                f"{return_part}{best_part} t={time.time()-t0:.1f}s"
            )
    finally:
        for env in rollout_envs.values():
            try:
                env.close()
            except Exception:
                pass

    save_student_checkpoint(
        final_checkpoint,
        policy=policy,
        optimizer_state=optimizer.state_dict(),
        config=config,
        epoch=config.total_epochs - 1,
        metrics=eval_history[-1],
        num_teachers=bank.num_teachers,
    )
    summary = {
        "config": config.to_jsonable(),
        "num_teachers": bank.num_teachers,
        "debug_teacher_limit": bank.debug_teacher_limit,
        "best_checkpoint": str(best_checkpoint),
        "final_checkpoint": str(final_checkpoint),
        "best_metrics": best_metrics,
        "eval_history": eval_history,
    }
    summary_path = output_dir / "summary.json"
    write_student_json(summary_path, summary)
    print(
        f"[distill] complete: epochs={config.total_epochs} teachers={bank.num_teachers} "
        f"best_return={float(best_metrics['student_return_mean']):.1f}"
    )
    return StudentTrainingResult(
        output_dir=output_dir,
        final_checkpoint=final_checkpoint,
        best_checkpoint=best_checkpoint,
        summary_path=summary_path,
        epochs_completed=config.total_epochs,
        num_teachers=bank.num_teachers,
        best_metrics=best_metrics,
    )
