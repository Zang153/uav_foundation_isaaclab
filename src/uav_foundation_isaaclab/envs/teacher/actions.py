"""Custom ActionTerm: explicit rotor dynamics + thrust curve, body-frame wrench injection.

Mirrors mjlab's `TeacherRotorDynamicsAction`. The policy outputs a normalized
4-vector in [-1, 1]; this is mapped to motor angular-rate setpoints, advanced
through a first-order motor model, run through the rotor's thrust curve, and
the resulting body-frame force/torque is set on the asset's permanent wrench
composer at every simulation sub-step.
"""
from __future__ import annotations

from dataclasses import MISSING
from typing import TYPE_CHECKING

import math
import torch

from isaaclab.managers.action_manager import ActionTerm
from isaaclab.managers.manager_term_cfg import ActionTermCfg
from isaaclab.utils import configclass

from uav_foundation_isaaclab.airframes.spec import AirframeSpec
from uav_foundation_isaaclab.rl.action_mapping import (
    motor_omega_to_policy,
    policy_to_motor_omega,
)
from uav_foundation_isaaclab.envs.teacher.dynamics import body_wrench_from_rotor_thrusts


if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


@configclass
class TeacherRotorDynamicsActionCfg(ActionTermCfg):
    spec: AirframeSpec = MISSING
    use_permanent_wrench_composer: bool = True
    class_type: type = MISSING


class TeacherRotorDynamicsAction(ActionTerm):
    cfg: TeacherRotorDynamicsActionCfg

    def __init__(self, cfg: TeacherRotorDynamicsActionCfg, env: "ManagerBasedEnv") -> None:
        super().__init__(cfg=cfg, env=env)
        self.spec = cfg.spec
        self.ctrl_min = float(self.spec.ctrl_range[0])
        self.ctrl_max = float(self.spec.ctrl_range[1])
        self.hover_omega = float(self.spec.hover_guess)
        self.hover_policy_action = float(motor_omega_to_policy(self.hover_omega, self.ctrl_min, self.ctrl_max))
        self._action_dim = 4

        device = self.device
        self._raw_actions = torch.full(
            (self.num_envs, self._action_dim),
            self.hover_policy_action,
            dtype=torch.float32,
            device=device,
        )
        self._previous_raw_actions = self._raw_actions.clone()
        self._processed_actions = torch.zeros_like(self._raw_actions)
        self._setpoint = torch.full_like(self._raw_actions, self.hover_omega)
        self._motor_omega = torch.full_like(self._raw_actions, self.hover_omega)

        self._thrust_coeffs = torch.tensor(self.spec.thrust_curve_coeffs, dtype=torch.float32, device=device)
        self._torque_coeffs = torch.tensor(self.spec.torque_coeffs, dtype=torch.float32, device=device)
        self._rotor_positions_b = torch.tensor(self.spec.rotor_positions_flu_m, dtype=torch.float32, device=device)
        self._tau_up = float(self.spec.motor_tau_up_s)
        self._tau_down = float(self.spec.motor_tau_down_s)

    @property
    def action_dim(self) -> int:
        return self._action_dim

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def previous_raw_actions(self) -> torch.Tensor:
        return self._previous_raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._processed_actions

    @property
    def motor_omega(self) -> torch.Tensor:
        return self._motor_omega

    @property
    def setpoint(self) -> torch.Tensor:
        return self._setpoint

    def process_actions(self, actions: torch.Tensor) -> None:
        self._previous_raw_actions.copy_(self._raw_actions)
        self._raw_actions[:] = actions.to(self.device).clamp(-1.0, 1.0)
        self._setpoint[:] = policy_to_motor_omega(self._raw_actions, self.ctrl_min, self.ctrl_max)
        self._processed_actions[:] = self._setpoint

    def apply_actions(self) -> None:
        dt = float(self._env.physics_dt)
        self._advance_motor_state(dt)
        force_b, torque_b = self._compute_body_wrench()
        self._set_wrench(force_b, torque_b)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None:
            sl: slice | torch.Tensor = slice(None)
        else:
            sl = env_ids
        self._raw_actions[sl] = self.hover_policy_action
        self._previous_raw_actions[sl] = self.hover_policy_action
        self._setpoint[sl] = self.hover_omega
        self._motor_omega[sl] = self.hover_omega

    def set_motor_state(
        self,
        *,
        policy_action: torch.Tensor | float,
        motor_omega: torch.Tensor | float,
        env_ids: torch.Tensor | slice | None = None,
    ) -> None:
        if env_ids is None:
            sl: slice | torch.Tensor = slice(None)
        else:
            sl = env_ids
        if isinstance(policy_action, float):
            self._raw_actions[sl] = policy_action
            self._previous_raw_actions[sl] = policy_action
        else:
            policy_action_tensor = policy_action.to(self.device, dtype=torch.float32)
            self._raw_actions[sl] = policy_action_tensor
            self._previous_raw_actions[sl] = policy_action_tensor
        if isinstance(motor_omega, float):
            self._motor_omega[sl] = motor_omega
        else:
            self._motor_omega[sl] = motor_omega.to(self.device, dtype=torch.float32)
        self._setpoint[sl] = self._motor_omega[sl]

    def _advance_motor_state(self, dt: float) -> None:
        alpha_up = math.exp(-dt / max(self._tau_up, 1e-6))
        alpha_down = math.exp(-dt / max(self._tau_down, 1e-6))
        spinning_up = self._motor_omega <= self._setpoint
        alpha = torch.where(
            spinning_up,
            torch.full_like(self._motor_omega, alpha_up),
            torch.full_like(self._motor_omega, alpha_down),
        )
        self._motor_omega = alpha * self._motor_omega + (1.0 - alpha) * self._setpoint

    def _compute_body_wrench(self) -> tuple[torch.Tensor, torch.Tensor]:
        c0, c1, c2 = self._thrust_coeffs[0], self._thrust_coeffs[1], self._thrust_coeffs[2]
        omega = self._motor_omega
        thrusts = c0 + c1 * omega + c2 * omega * omega

        return body_wrench_from_rotor_thrusts(
            rotor_positions_b=self._rotor_positions_b,
            torque_coeffs=self._torque_coeffs,
            thrusts=thrusts,
        )

    def _set_wrench(self, force_b: torch.Tensor, torque_b: torch.Tensor) -> None:
        forces = force_b.unsqueeze(1)
        torques = torque_b.unsqueeze(1)
        if self.cfg.use_permanent_wrench_composer:
            try:
                composer = self._asset.permanent_wrench_composer
                composer.set_forces_and_torques(forces=forces, torques=torques, is_global=False)
                return
            except AttributeError:
                pass
        self._asset.set_external_force_and_torque(forces=forces, torques=torques)
