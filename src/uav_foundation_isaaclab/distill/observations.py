from __future__ import annotations

from collections.abc import Mapping

import torch


def _quat_to_rotmat_flat(quat: torch.Tensor) -> torch.Tensor:
    w = quat[:, 0]
    x = quat[:, 1]
    y = quat[:, 2]
    z = quat[:, 3]
    r00 = 1 - 2 * (y * y + z * z)
    r01 = 2 * (x * y - w * z)
    r02 = 2 * (x * z + w * y)
    r10 = 2 * (x * y + w * z)
    r11 = 1 - 2 * (x * x + z * z)
    r12 = 2 * (y * z - w * x)
    r20 = 2 * (x * z - w * y)
    r21 = 2 * (y * z + w * x)
    r22 = 1 - 2 * (x * x + y * y)
    return torch.stack([r00, r01, r02, r10, r11, r12, r20, r21, r22], dim=-1)


def teacher_obs_from_observations(
    observations: Mapping[str, torch.Tensor],
    group_name: str = "actor",
) -> torch.Tensor:
    obs = observations[group_name]
    if not isinstance(obs, torch.Tensor):
        raise TypeError(f"observation group {group_name!r} is not a tensor")
    return obs


def student_obs_from_env(
    base_env,
    steady_state_offset: torch.Tensor,
    *,
    entity_name: str = "robot",
) -> torch.Tensor:
    """22-D student observation built from on-policy env state.

    The mjlab port used `root_link_pos_w` etc.; Isaac Lab's `RigidObjectData`
    exposes `root_pos_w`, `root_quat_w`, `root_lin_vel_w`, `root_ang_vel_b`
    on a single rigid body. We use those.
    """
    robot = base_env.scene[entity_name]
    data = robot.data
    device = data.root_pos_w.device
    offset = steady_state_offset.to(device=device, dtype=torch.float32)
    if offset.ndim == 1:
        offset = offset.unsqueeze(0).expand(data.root_pos_w.shape[0], -1)
    position_rel_origin = data.root_pos_w - base_env.scene.env_origins.to(device=device)
    student_position = position_rel_origin - offset
    attitude = _quat_to_rotmat_flat(data.root_quat_w)
    linear_velocity = data.root_lin_vel_w
    angular_velocity = data.root_ang_vel_b
    action_history = base_env.action_manager.action
    if action_history.shape[-1] != 4:
        raise ValueError(f"student observation expects one 4D action history, got {tuple(action_history.shape)}")
    return torch.cat(
        [student_position, attitude, linear_velocity, angular_velocity, action_history],
        dim=-1,
    )
