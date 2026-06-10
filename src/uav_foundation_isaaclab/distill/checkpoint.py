from __future__ import annotations

import json
from pathlib import Path

import torch

from .config import StudentDistillConfig
from .student_policy import StudentPolicy


def _jsonify(value: object) -> object:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonify(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_jsonify(item) for item in value]
    if isinstance(value, list):
        return [_jsonify(item) for item in value]
    return value


def save_student_checkpoint(
    path: str | Path,
    *,
    policy: StudentPolicy,
    optimizer_state: dict[str, object],
    config: StudentDistillConfig,
    epoch: int,
    metrics: dict[str, object],
    num_teachers: int,
) -> None:
    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, object] = {
        "checkpoint_type": "student_distillation",
        "epoch": int(epoch),
        "obs_dim": policy.obs_dim,
        "act_dim": policy.act_dim,
        "hidden_dim": policy.hidden_dim,
        "policy_state": policy.state_dict(),
        "optimizer_state": optimizer_state,
        "config": config.to_jsonable(),
        "metrics": metrics,
        "num_teachers": int(num_teachers),
    }
    torch.save(payload, checkpoint_path)


def write_student_json(path: str | Path, payload: object) -> None:
    resolved_path = Path(path)
    resolved_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_path.write_text(json.dumps(_jsonify(payload), indent=2, sort_keys=True), encoding="utf-8")
