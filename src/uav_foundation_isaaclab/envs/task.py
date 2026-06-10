from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from uav_foundation_isaaclab.rl.action_mapping import motor_omega_to_policy


@dataclass(frozen=True)
class TeacherTaskConfig:
    target_pos: tuple[float, float, float] = (0.0, 0.0, 1.0)
    control_dt: float = 0.01
    physics_dt: float = 0.001
    obs_dim: int = 26
    act_dim: int = 4
    max_episode_steps: int = 500
    benchmark_task: str | None = None
    benchmark_transient_cycles: int = 2
    benchmark_periodic_total_cycles: int = 5
    benchmark_waypoint_total_loops: int = 5
    benchmark_circle_period_s: float = 6.0
    benchmark_figure8_period_s: float = 6.0
    benchmark_star_period_s: float = 6.0
    benchmark_waypoint_hold_s: float = 3.0
    benchmark_circle_radius_m: float = 1.0
    benchmark_figure8_radius_m: float = 1.0
    benchmark_star_radius_m: float = 1.0
    benchmark_waypoint_half_span_m: float = 0.5
    benchmark_init_position_jitter_m: float = 0.15
    benchmark_init_max_angle_rad: float = math.radians(10.0)
    benchmark_init_max_linear_velocity: float = 0.2
    benchmark_init_max_angular_velocity: float = 0.3
    benchmark_min_height_m: float = 0.5
    max_position_factor: float = 20.0
    max_linear_velocity: float = 2.0
    max_angular_velocity: float = 35.0
    attitude_weight: float = 0.2
    survival_reward: float = 1.5
    terminal_penalty: float = 100.0
    tracking_probability: float = 0.5
    langevin_gamma: float = 1.0
    langevin_omega: float = 2.0
    langevin_sigma: float = 0.5
    langevin_alpha: float = 0.01
    init_guidance_prob: float = 0.1
    init_max_position_factor: float = 10.0
    init_max_angle_rad: float = math.pi / 2.0
    init_max_linear_velocity: float = 1.0
    init_max_angular_velocity: float = 1.0


def isaaclab_reward_weight_for_unscaled_returns(control_dt: float) -> float:
    """Offset Isaac Lab RewardManager's implicit ``* dt`` scaling.

    The MJLab teacher env uses ``scale_rewards_by_dt=False``. Isaac Lab always
    multiplies each reward term by env step dt, so use this as the term weight
    when the reward function already returns per-control-step reward.
    """
    dt = float(control_dt)
    if dt <= 0.0:
        raise ValueError(f"control_dt must be positive, got {control_dt}")
    return 1.0 / dt


def quat_to_rotmat_flat(quat: torch.Tensor) -> torch.Tensor:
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


def get_obs(
    pos: torch.Tensor,
    quat: torch.Tensor,
    vel: torch.Tensor,
    omega_body: torch.Tensor,
    prev_action: torch.Tensor,
    motor_omega: torch.Tensor,
    p_ref: torch.Tensor,
    v_ref: torch.Tensor,
) -> torch.Tensor:
    pos_error = pos - p_ref
    vel_error = vel - v_ref
    return torch.cat([pos_error, quat_to_rotmat_flat(quat), vel_error, omega_body, prev_action, motor_omega], dim=-1)


def get_reward(
    cfg: TeacherTaskConfig,
    pos: torch.Tensor,
    quat: torch.Tensor,
    action: torch.Tensor,
    prev_action: torch.Tensor,
    terminated: torch.Tensor,
    p_ref: torch.Tensor,
) -> torch.Tensor:
    pos_penalty = -torch.norm(pos - p_ref, dim=-1)
    q_z = quat[:, 3]
    att_penalty = -cfg.attitude_weight * torch.arccos((1.0 - q_z.abs()).clamp(-1.0, 1.0))
    smooth_penalty = -torch.norm(action - prev_action, dim=-1)
    term_penalty = -cfg.terminal_penalty * terminated.float()
    return pos_penalty + att_penalty + smooth_penalty + cfg.survival_reward + term_penalty


def is_terminated(
    cfg: TeacherTaskConfig,
    pos: torch.Tensor,
    vel: torch.Tensor,
    omega_body: torch.Tensor,
    l_arm: float,
    p_ref: torch.Tensor,
) -> torch.Tensor:
    pos_limit = (pos - p_ref).abs().amax(dim=-1) > cfg.max_position_factor * l_arm
    vel_limit = vel.abs().amax(dim=-1) > cfg.max_linear_velocity
    omega_limit = omega_body.abs().amax(dim=-1) > cfg.max_angular_velocity
    return pos_limit | vel_limit | omega_limit


def is_truncated(cfg: TeacherTaskConfig, step_count: torch.Tensor) -> torch.Tensor:
    return step_count >= cfg.max_episode_steps


def sample_langevin_step(
    cfg: TeacherTaskConfig,
    p_ref: torch.Tensor,
    v_ref: torch.Tensor,
    l_arm: float,
    dt: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    target = torch.tensor(cfg.target_pos, dtype=p_ref.dtype, device=p_ref.device)
    position_offset = p_ref - target
    d_w = math.sqrt(dt) * torch.randn_like(v_ref)
    raw_v_ref = (
        v_ref
        + (-cfg.langevin_gamma * v_ref - (cfg.langevin_omega ** 2) * position_offset) * dt
        + cfg.langevin_sigma * d_w
    )
    new_v_ref = cfg.langevin_alpha * raw_v_ref + (1.0 - cfg.langevin_alpha) * v_ref
    new_p_ref = p_ref + new_v_ref * dt
    _ = l_arm
    return new_p_ref, new_v_ref


def sample_initial_state(
    cfg: TeacherTaskConfig,
    n: int,
    l_arm: float,
    hover_omega: float,
    device: torch.device,
    ctrl_min: float,
    ctrl_max: float,
) -> dict[str, torch.Tensor]:
    target = torch.tensor(cfg.target_pos, dtype=torch.float32, device=device)
    pos = target.unsqueeze(0) + (torch.rand(n, 3, device=device) * 2 - 1) * cfg.init_max_position_factor * l_arm

    axis = torch.randn(n, 3, device=device)
    axis = axis / torch.norm(axis, dim=-1, keepdim=True).clamp(min=1e-6)
    angle = torch.rand(n, 1, device=device) * cfg.init_max_angle_rad
    quat = torch.cat([torch.cos(angle / 2.0), torch.sin(angle / 2.0) * axis], dim=-1)

    vel = (torch.rand(n, 3, device=device) * 2 - 1) * cfg.init_max_linear_velocity
    omega_body = (torch.rand(n, 3, device=device) * 2 - 1) * cfg.init_max_angular_velocity
    motor_omega = torch.full((n, 4), hover_omega, dtype=torch.float32, device=device)
    hover_action = float(motor_omega_to_policy(hover_omega, ctrl_min, ctrl_max))
    prev_action = torch.full((n, 4), hover_action, dtype=torch.float32, device=device)

    guided_mask = torch.rand(n, device=device) < cfg.init_guidance_prob
    pos[guided_mask] = target
    quat[guided_mask] = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    vel[guided_mask] = 0.0
    omega_body[guided_mask] = 0.0

    return {
        "pos": pos.float(),
        "quat": quat.float(),
        "vel": vel.float(),
        "omega_body": omega_body.float(),
        "motor_omega": motor_omega,
        "prev_action": prev_action,
        "step_count": torch.zeros(n, dtype=torch.long, device=device),
    }


class TeacherTask:
    """RAPTOR-style recovery + trajectory-tracking task bundle (backend-agnostic)."""

    def __init__(
        self,
        l_arm: float,
        hover_omega: float,
        ctrl_min: float = 0.0,
        ctrl_max: float = 1.0,
        config: TeacherTaskConfig | None = None,
    ) -> None:
        self.config = config or TeacherTaskConfig()
        self.l_arm = l_arm
        self.hover_omega = hover_omega
        self.ctrl_min = ctrl_min
        self.ctrl_max = ctrl_max
        self.obs_dim = self.config.obs_dim
        self.act_dim = self.config.act_dim

    def sample_initial_state(self, n: int, device: torch.device) -> dict[str, torch.Tensor]:
        return sample_initial_state(
            self.config,
            n,
            self.l_arm,
            self.hover_omega,
            device,
            ctrl_min=self.ctrl_min,
            ctrl_max=self.ctrl_max,
        )

    def get_obs(self, pos, quat, vel, omega_body, prev_action, motor_omega, p_ref, v_ref) -> torch.Tensor:
        return get_obs(pos, quat, vel, omega_body, prev_action, motor_omega, p_ref, v_ref)

    def get_reward(self, pos, quat, action, prev_action, terminated, p_ref) -> torch.Tensor:
        return get_reward(self.config, pos, quat, action, prev_action, terminated, p_ref)

    def is_terminated(self, pos, vel, omega_body, p_ref) -> torch.Tensor:
        return is_terminated(self.config, pos, vel, omega_body, self.l_arm, p_ref)

    def is_truncated(self, step_count) -> torch.Tensor:
        return is_truncated(self.config, step_count)

    def langevin_step(self, p_ref: torch.Tensor, v_ref: torch.Tensor, dt: float) -> tuple[torch.Tensor, torch.Tensor]:
        return sample_langevin_step(self.config, p_ref, v_ref, self.l_arm, dt)
