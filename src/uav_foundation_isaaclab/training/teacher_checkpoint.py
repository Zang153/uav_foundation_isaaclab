from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from uav_foundation_isaaclab.envs.task import TeacherTaskConfig
from uav_foundation_isaaclab.rl.sac import SACAgent, SACConfig


def _jsonable_dataclass(value: object) -> dict[str, object]:
    return asdict(value) if hasattr(value, "__dataclass_fields__") else {}


def save_teacher_checkpoint(
    path: str | Path,
    *,
    agent: SACAgent,
    env_step: int,
    variant_id: str,
    usd_path: str | Path,
    obs_dim: int,
    act_dim: int,
    task_config: TeacherTaskConfig,
    sac_config: SACConfig,
    best_eval: dict[str, object] | None = None,
) -> None:
    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, object] = {
        "checkpoint_type": "teacher_sac",
        "variant_id": str(variant_id),
        "usd_path": str(Path(usd_path)),
        "obs_dim": int(obs_dim),
        "act_dim": int(act_dim),
        "env_step": int(env_step),
        "task_config": _jsonable_dataclass(task_config),
        "sac_config": _jsonable_dataclass(sac_config),
        "actor": agent.actor.state_dict(),
        "critic1": agent.critic1.state_dict(),
        "critic2": agent.critic2.state_dict(),
        "critic1_target": agent.critic1_target.state_dict(),
        "critic2_target": agent.critic2_target.state_dict(),
        "log_alpha": agent.log_alpha.detach().cpu(),
        "n_updates": int(getattr(agent, "_n_updates", 0)),
    }
    if best_eval is not None:
        payload["best_eval"] = dict(best_eval)
    torch.save(payload, checkpoint_path)


def load_teacher_checkpoint_record(path: str | Path, device: str | torch.device = "cpu") -> dict[str, Any]:
    return torch.load(Path(path), map_location=torch.device(device), weights_only=False)


def restore_teacher_agent(
    checkpoint: dict[str, Any],
    *,
    device: str | torch.device = "cpu",
    obs_dim: int | None = None,
    act_dim: int | None = None,
) -> SACAgent:
    resolved_device = torch.device(device)
    resolved_obs_dim = int(checkpoint.get("obs_dim", obs_dim if obs_dim is not None else 26))
    resolved_act_dim = int(checkpoint.get("act_dim", act_dim if act_dim is not None else 4))
    sac_payload = checkpoint.get("sac_config")
    sac_config = SACConfig(**sac_payload) if isinstance(sac_payload, dict) else SACConfig()
    agent = SACAgent(obs_dim=resolved_obs_dim, act_dim=resolved_act_dim, device=resolved_device, config=sac_config)
    agent.actor.load_state_dict(checkpoint["actor"])
    agent.critic1.load_state_dict(checkpoint["critic1"])
    agent.critic2.load_state_dict(checkpoint["critic2"])
    if "critic1_target" in checkpoint:
        agent.critic1_target.load_state_dict(checkpoint["critic1_target"])
    else:
        agent.critic1_target.load_state_dict(agent.critic1.state_dict())
    if "critic2_target" in checkpoint:
        agent.critic2_target.load_state_dict(checkpoint["critic2_target"])
    else:
        agent.critic2_target.load_state_dict(agent.critic2.state_dict())
    if "log_alpha" in checkpoint:
        log_alpha = checkpoint["log_alpha"]
        if isinstance(log_alpha, torch.Tensor):
            agent.log_alpha.data.copy_(log_alpha.to(resolved_device))
        else:
            agent.log_alpha.data.fill_(float(log_alpha))
    agent._n_updates = int(checkpoint.get("n_updates", 0))
    return agent


def load_teacher_checkpoint(
    path: str | Path,
    *,
    device: str | torch.device = "cpu",
    obs_dim: int | None = None,
    act_dim: int | None = None,
) -> tuple[SACAgent, dict[str, Any]]:
    checkpoint = load_teacher_checkpoint_record(path, device=device)
    return restore_teacher_agent(checkpoint, device=device, obs_dim=obs_dim, act_dim=act_dim), checkpoint


def prune_step_checkpoints(directory: str | Path, *, keep: int) -> None:
    if keep < 0:
        raise ValueError(f"keep must be non-negative, got {keep}")
    root = Path(directory)
    step_paths = sorted(root.glob("step_*.pt"))
    remove_count = max(len(step_paths) - keep, 0)
    for path in step_paths[:remove_count]:
        path.unlink(missing_ok=True)
