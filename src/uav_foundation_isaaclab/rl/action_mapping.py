from __future__ import annotations

from typing import Any

import numpy as np
import torch


POLICY_ACTION_SPACE = "raptor_policy_v1"
POLICY_ACTION_LOW = -1.0
POLICY_ACTION_HIGH = 1.0


def _validate_ctrl_range(ctrl_min: float, ctrl_max: float) -> tuple[float, float]:
    ctrl_min = float(ctrl_min)
    ctrl_max = float(ctrl_max)
    if ctrl_max <= ctrl_min:
        raise ValueError(f"Invalid control range [{ctrl_min}, {ctrl_max}].")
    return ctrl_min, ctrl_max


def policy_to_motor_omega(
    action: torch.Tensor | np.ndarray | float,
    ctrl_min: float = 0.0,
    ctrl_max: float = 1.0,
) -> torch.Tensor | np.ndarray | float:
    ctrl_min, ctrl_max = _validate_ctrl_range(ctrl_min, ctrl_max)
    scale = ctrl_max - ctrl_min
    if isinstance(action, torch.Tensor):
        clipped = action.clamp(POLICY_ACTION_LOW, POLICY_ACTION_HIGH)
        return ctrl_min + 0.5 * (clipped + 1.0) * scale
    clipped = np.clip(np.asarray(action, dtype=np.float32), POLICY_ACTION_LOW, POLICY_ACTION_HIGH)
    mapped = ctrl_min + 0.5 * (clipped + 1.0) * scale
    if np.isscalar(action):
        return float(mapped)
    return mapped


def motor_omega_to_policy(
    omega: torch.Tensor | np.ndarray | float,
    ctrl_min: float = 0.0,
    ctrl_max: float = 1.0,
) -> torch.Tensor | np.ndarray | float:
    ctrl_min, ctrl_max = _validate_ctrl_range(ctrl_min, ctrl_max)
    scale = ctrl_max - ctrl_min
    if isinstance(omega, torch.Tensor):
        clipped = omega.clamp(ctrl_min, ctrl_max)
        return 2.0 * (clipped - ctrl_min) / scale - 1.0
    clipped = np.clip(np.asarray(omega, dtype=np.float32), ctrl_min, ctrl_max)
    mapped = 2.0 * (clipped - ctrl_min) / scale - 1.0
    if np.isscalar(omega):
        return float(mapped)
    return mapped


def require_action_space(action_space: Any, *, path: str | None = None, kind: str = "checkpoint") -> None:
    if action_space == POLICY_ACTION_SPACE:
        return
    source = f" '{path}'" if path is not None else ""
    raise ValueError(
        f"Incompatible {kind}{source}: expected action_space='{POLICY_ACTION_SPACE}', got {action_space!r}."
    )
