from __future__ import annotations

import torch


def quat_apply(quat: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    """Rotate body-frame vectors into world frame with ``wxyz`` quaternions."""
    w = quat[:, 0:1]
    xyz = quat[:, 1:4]
    uv = torch.cross(xyz, vec, dim=-1)
    uuv = torch.cross(xyz, uv, dim=-1)
    return vec + 2.0 * (w * uv + uuv)


def body_wrench_from_rotor_thrusts(
    *,
    rotor_positions_b: torch.Tensor,
    torque_coeffs: torch.Tensor,
    thrusts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    force_b = thrusts.new_zeros((thrusts.shape[0], 3))
    torque_b = thrusts.new_empty((thrusts.shape[0], 3))
    force_b[:, 2] = thrusts.sum(dim=-1)
    torque_b[:, 0] = (thrusts * rotor_positions_b[:, 1]).sum(dim=-1)
    torque_b[:, 1] = -(thrusts * rotor_positions_b[:, 0]).sum(dim=-1)
    torque_b[:, 2] = (torque_coeffs * thrusts).sum(dim=-1)
    return force_b, torque_b
