"""MDP terms (observations / rewards / terminations / commands) for the teacher env."""
from __future__ import annotations

from dataclasses import MISSING
import math
from typing import TYPE_CHECKING

import torch

from isaaclab.managers.command_manager import CommandTerm, CommandTermCfg
from isaaclab.managers.scene_entity_cfg import SceneEntityCfg
from isaaclab.utils import configclass

from uav_foundation_isaaclab.envs.task import (
    TeacherTaskConfig,
    quat_to_rotmat_flat,
)
from uav_foundation_isaaclab.envs.teacher.dynamics import quat_apply

from .benchmarks import BenchmarkReference, build_benchmark_reference, normalize_benchmark_task_name


if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


# ---------------------------------------------------------------------------
# Command term: Langevin-driven reference trajectory + initial state sampling
# ---------------------------------------------------------------------------


@configclass
class TeacherReferenceCommandCfg(CommandTermCfg):
    asset_name: str = "robot"
    task_config: TeacherTaskConfig = MISSING
    arm_length_m: float = MISSING
    hover_omega: float = MISSING
    ctrl_range: tuple[float, float] = (0.0, 1.0)
    class_type: type = MISSING


class TeacherReferenceCommand(CommandTerm):
    cfg: TeacherReferenceCommandCfg

    def __init__(self, cfg: TeacherReferenceCommandCfg, env: "ManagerBasedRLEnv") -> None:
        super().__init__(cfg, env)
        self.task_config = cfg.task_config
        self.arm_length_m = float(cfg.arm_length_m)
        self.hover_omega = float(cfg.hover_omega)
        self.ctrl_min, self.ctrl_max = (float(cfg.ctrl_range[0]), float(cfg.ctrl_range[1]))
        self.robot = env.scene[cfg.asset_name]
        device = torch.device(env.device)
        self.target_pos_w = torch.tensor(self.task_config.target_pos, dtype=torch.float32, device=device)
        self.reference_position_w = self.target_pos_w.repeat(self.num_envs, 1)
        self.reference_linear_velocity_w = torch.zeros(self.num_envs, 3, dtype=torch.float32, device=device)
        self.is_tracking = torch.zeros(self.num_envs, dtype=torch.bool, device=device)
        self.raw_position_offset = torch.zeros(self.num_envs, 3, dtype=torch.float32, device=device)
        self.raw_linear_velocity_offset = torch.zeros(self.num_envs, 3, dtype=torch.float32, device=device)
        self.benchmark_task_name = normalize_benchmark_task_name(self.task_config.benchmark_task)
        self.benchmark_reference: BenchmarkReference | None = None
        self.benchmark_step_index = torch.zeros(self.num_envs, dtype=torch.long, device=device)
        if self.benchmark_task_name is not None:
            self.set_benchmark_task(self.benchmark_task_name)

    @property
    def command(self) -> torch.Tensor:
        return torch.cat([self.reference_position_w, self.reference_linear_velocity_w], dim=-1)

    def _update_metrics(self) -> None:  # noqa: D401
        pass

    def set_benchmark_task(self, task_name: str | None) -> None:
        self.benchmark_task_name = normalize_benchmark_task_name(task_name)
        if self.benchmark_task_name is None:
            self.benchmark_reference = None
            self.benchmark_step_index.zero_()
            return
        self.benchmark_reference = build_benchmark_reference(
            self.benchmark_task_name,
            target_pos=self.task_config.target_pos,
            control_dt=float(self.task_config.control_dt),
            device=torch.device(self._env.device),
            config=self.task_config,
        )
        self.benchmark_step_index.zero_()

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        if self.benchmark_reference is not None:
            self._resample_benchmark_command(env_ids)
            return
        env = self._env
        device = torch.device(env.device)
        cfg = self.task_config
        n = int(env_ids.numel())
        if n == 0:
            return

        origins = env.scene.env_origins[env_ids]
        self.is_tracking[env_ids] = torch.rand(n, device=device) < float(cfg.tracking_probability)
        # reference: target + env origin
        self.reference_position_w[env_ids] = self.target_pos_w + origins
        self.reference_linear_velocity_w[env_ids] = 0.0
        self.raw_position_offset[env_ids] = 0.0
        self.raw_linear_velocity_offset[env_ids] = 0.0

        # initial root pose: random within position factor of target
        position_scale = cfg.init_max_position_factor * self.arm_length_m
        root_position = self.reference_position_w[env_ids].clone()
        root_position += (torch.rand(n, 3, device=device) * 2.0 - 1.0) * position_scale

        # random small attitude
        axis = torch.randn(n, 3, device=device)
        axis = axis / torch.norm(axis, dim=-1, keepdim=True).clamp(min=1e-6)
        angle = torch.rand(n, 1, device=device) * cfg.init_max_angle_rad
        root_quat = torch.cat([torch.cos(angle / 2.0), torch.sin(angle / 2.0) * axis], dim=-1)

        root_lin_vel_w = (torch.rand(n, 3, device=device) * 2.0 - 1.0) * cfg.init_max_linear_velocity
        root_ang_vel_b = (torch.rand(n, 3, device=device) * 2.0 - 1.0) * cfg.init_max_angular_velocity
        root_ang_vel_w = quat_apply(root_quat, root_ang_vel_b)

        guidance_mask = torch.rand(n, device=device) < cfg.init_guidance_prob
        if guidance_mask.any():
            root_position[guidance_mask] = self.reference_position_w[env_ids][guidance_mask]
            root_quat[guidance_mask] = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
            root_lin_vel_w[guidance_mask] = 0.0
            root_ang_vel_w[guidance_mask] = 0.0

        pose = torch.cat([root_position, root_quat], dim=-1)
        velocity = torch.cat([root_lin_vel_w, root_ang_vel_w], dim=-1)
        self.robot.write_root_pose_to_sim(pose, env_ids=env_ids)
        self.robot.write_root_velocity_to_sim(velocity, env_ids=env_ids)

        # reset action term motor state to hover
        action_term = env.action_manager.get_term("rotor_ctrl")
        from .actions import TeacherRotorDynamicsAction
        if isinstance(action_term, TeacherRotorDynamicsAction):
            hover_action = float(2.0 * (self.hover_omega - self.ctrl_min) / (self.ctrl_max - self.ctrl_min) - 1.0)
            env.action_manager.action[env_ids] = hover_action
            env.action_manager.prev_action[env_ids] = hover_action
            action_term.set_motor_state(
                policy_action=hover_action,
                motor_omega=self.hover_omega,
                env_ids=env_ids,
            )

    def _resample_benchmark_command(self, env_ids: torch.Tensor) -> None:
        env = self._env
        device = torch.device(env.device)
        cfg = self.task_config
        reference = self.benchmark_reference
        if reference is None:
            return
        n = int(env_ids.numel())
        if n == 0:
            return
        self.is_tracking[env_ids] = True
        self.benchmark_step_index[env_ids] = 0
        self.raw_position_offset[env_ids] = 0.0
        self.raw_linear_velocity_offset[env_ids] = 0.0
        origins = env.scene.env_origins[env_ids]
        first_ref = reference.p_ref[0].unsqueeze(0).repeat(n, 1)
        first_vel = reference.v_ref[0].unsqueeze(0).repeat(n, 1) if reference.v_ref is not None else torch.zeros(n, 3, dtype=torch.float32, device=device)
        self.reference_position_w[env_ids] = first_ref + origins
        self.reference_linear_velocity_w[env_ids] = first_vel

        root_position = self.reference_position_w[env_ids].clone()
        jitter = float(cfg.benchmark_init_position_jitter_m)
        if jitter > 0.0:
            root_position += (torch.rand(n, 3, device=device) * 2.0 - 1.0) * jitter
            root_position[:, 2] = root_position[:, 2].clamp_min(float(cfg.benchmark_min_height_m))

        axis = torch.randn(n, 3, device=device)
        axis = axis / torch.norm(axis, dim=-1, keepdim=True).clamp(min=1e-6)
        angle = torch.rand(n, 1, device=device) * float(cfg.benchmark_init_max_angle_rad)
        root_quat = torch.cat([torch.cos(angle / 2.0), torch.sin(angle / 2.0) * axis], dim=-1)
        root_lin_vel_w = (torch.rand(n, 3, device=device) * 2.0 - 1.0) * float(cfg.benchmark_init_max_linear_velocity)
        root_ang_vel_b = (torch.rand(n, 3, device=device) * 2.0 - 1.0) * float(cfg.benchmark_init_max_angular_velocity)
        root_ang_vel_w = quat_apply(root_quat, root_ang_vel_b)

        pose = torch.cat([root_position, root_quat], dim=-1)
        velocity = torch.cat([root_lin_vel_w, root_ang_vel_w], dim=-1)
        self.robot.write_root_pose_to_sim(pose, env_ids=env_ids)
        self.robot.write_root_velocity_to_sim(velocity, env_ids=env_ids)

        action_term = env.action_manager.get_term("rotor_ctrl")
        from .actions import TeacherRotorDynamicsAction
        if isinstance(action_term, TeacherRotorDynamicsAction):
            hover_action = float(2.0 * (self.hover_omega - self.ctrl_min) / (self.ctrl_max - self.ctrl_min) - 1.0)
            env.action_manager.action[env_ids] = hover_action
            env.action_manager.prev_action[env_ids] = hover_action
            action_term.set_motor_state(
                policy_action=hover_action,
                motor_omega=self.hover_omega,
                env_ids=env_ids,
            )

    def _update_command(self) -> None:
        if self.benchmark_reference is not None:
            self._update_benchmark_command()
            return
        env = self._env
        cfg = self.task_config
        if self.is_tracking.any():
            track_ids = self.is_tracking.nonzero(as_tuple=False).squeeze(-1)
            dt = float(cfg.control_dt)
            d_w = math.sqrt(dt) * torch.randn(len(track_ids), 3, device=env.device)
            new_raw_linear_velocity = (
                self.raw_linear_velocity_offset[track_ids]
                + (
                    -float(cfg.langevin_gamma) * self.raw_linear_velocity_offset[track_ids]
                    - (float(cfg.langevin_omega) ** 2) * self.raw_position_offset[track_ids]
                )
                * dt
                + float(cfg.langevin_sigma) * d_w
            )
            new_raw_position = self.raw_position_offset[track_ids] + new_raw_linear_velocity * dt
            new_smooth_velocity = (
                float(cfg.langevin_alpha) * new_raw_linear_velocity
                + (1.0 - float(cfg.langevin_alpha)) * self.reference_linear_velocity_w[track_ids]
            )
            smooth_position = (
                self.reference_position_w[track_ids]
                - self.target_pos_w
                - env.scene.env_origins[track_ids]
            )
            new_smooth_position = smooth_position + new_smooth_velocity * dt

            self.raw_position_offset[track_ids] = new_raw_position
            self.raw_linear_velocity_offset[track_ids] = new_raw_linear_velocity
            self.reference_position_w[track_ids] = (
                self.target_pos_w + env.scene.env_origins[track_ids] + new_smooth_position
            )
            self.reference_linear_velocity_w[track_ids] = new_smooth_velocity

        recovery_ids = (~self.is_tracking).nonzero(as_tuple=False).squeeze(-1)
        if len(recovery_ids) > 0:
            self.reference_position_w[recovery_ids] = self.target_pos_w + env.scene.env_origins[recovery_ids]
            self.reference_linear_velocity_w[recovery_ids] = 0.0

    def _update_benchmark_command(self) -> None:
        reference = self.benchmark_reference
        if reference is None:
            return
        env = self._env
        self.benchmark_step_index = torch.remainder(self.benchmark_step_index + 1, reference.total_steps)
        step_ids = self.benchmark_step_index
        self.reference_position_w = reference.p_ref.index_select(0, step_ids) + env.scene.env_origins
        if reference.v_ref is None:
            self.reference_linear_velocity_w.zero_()
        else:
            self.reference_linear_velocity_w = reference.v_ref.index_select(0, step_ids)


# ---------------------------------------------------------------------------
# Observation function (used as a single concatenated 26-d vector)
# ---------------------------------------------------------------------------


def teacher_observation_vector(env: "ManagerBasedRLEnv", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    pos_w = asset.data.root_pos_w
    quat_w = asset.data.root_quat_w
    lin_vel_w = asset.data.root_lin_vel_w
    ang_vel_b = asset.data.root_ang_vel_b
    cmd = env.command_manager.get_command("teacher_reference")
    p_ref = cmd[:, 0:3]
    v_ref = cmd[:, 3:6]
    pos_error = pos_w - p_ref
    vel_error = lin_vel_w - v_ref
    rotmat = quat_to_rotmat_flat(quat_w)

    action_term = env.action_manager.get_term("rotor_ctrl")
    prev_action = action_term.raw_actions
    motor_omega = getattr(action_term, "motor_omega", None)
    if motor_omega is None:
        motor_omega = torch.zeros_like(prev_action)
    return torch.cat([pos_error, rotmat, vel_error, ang_vel_b, prev_action, motor_omega], dim=-1)


# ---------------------------------------------------------------------------
# Reward / termination functions
# ---------------------------------------------------------------------------


def teacher_reward(
    env: "ManagerBasedRLEnv",
    task_config: TeacherTaskConfig,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    pos_w = asset.data.root_pos_w
    quat_w = asset.data.root_quat_w
    cmd = env.command_manager.get_command("teacher_reference")
    p_ref = cmd[:, 0:3]
    action_term = env.action_manager.get_term("rotor_ctrl")
    action = action_term.raw_actions
    prev_action = getattr(action_term, "previous_raw_actions", None)
    if prev_action is None:
        prev_action = action

    pos_penalty = -torch.norm(pos_w - p_ref, dim=-1)
    q_z = quat_w[:, 3]
    att_penalty = -task_config.attitude_weight * torch.arccos((1.0 - q_z.abs()).clamp(-1.0, 1.0))
    smooth_penalty = -torch.norm(action - prev_action, dim=-1)
    terminated = env.termination_manager.terminated
    term_penalty = -task_config.terminal_penalty * terminated.float()
    return pos_penalty + att_penalty + smooth_penalty + task_config.survival_reward + term_penalty


def teacher_terminated(
    env: "ManagerBasedRLEnv",
    task_config: TeacherTaskConfig,
    arm_length_m: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    pos_w = asset.data.root_pos_w
    lin_vel_w = asset.data.root_lin_vel_w
    ang_vel_b = asset.data.root_ang_vel_b
    cmd = env.command_manager.get_command("teacher_reference")
    p_ref = cmd[:, 0:3]
    pos_limit = (pos_w - p_ref).abs().amax(dim=-1) > task_config.max_position_factor * arm_length_m
    vel_limit = lin_vel_w.abs().amax(dim=-1) > task_config.max_linear_velocity
    omega_limit = ang_vel_b.abs().amax(dim=-1) > task_config.max_angular_velocity
    return pos_limit | vel_limit | omega_limit
