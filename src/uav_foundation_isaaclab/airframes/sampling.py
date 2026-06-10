from __future__ import annotations

from dataclasses import dataclass
import math
import random

import numpy as np


DEFAULT_TEMPLATE_ID = "teacher_uav_minimal_random"
DEFAULT_BODY_NAME = "uav"
DEFAULT_PREFIX = "teacher_uav_random"
TORQUE_SIGN_PATTERN = np.asarray([-1.0, 1.0, -1.0, 1.0], dtype=np.float64)
CRAZYFLIE_BASELINE_CF_COEFFS = np.asarray([0.038, 0.154, 0.987], dtype=np.float64)
NORMALIZED_CRAZYFLIE_CF_COEFFS = CRAZYFLIE_BASELINE_CF_COEFFS / float(np.sum(CRAZYFLIE_BASELINE_CF_COEFFS))
CRAZYFLIE_MASS_SIZE_RATIO = 7.9


@dataclass(frozen=True)
class AirframeSample:
    template_id: str
    variant_id: str
    model_name: str
    body_name: str
    timestep: float
    spawn_height_m: float
    mass_kg: float
    inertia_diag_kgm2: tuple[float, float, float]
    center_of_mass_flu_m: tuple[float, float, float]
    arm_length_m: float
    mass_size_scale: float
    rotor_radius_m: float
    body_radius_m: float
    body_height_m: float
    arm_radius_m: float
    motor_offset_z_m: float
    thrust_to_weight_ratio: float
    torque_to_inertia_ratio: float
    thrust_curve_coeffs: tuple[float, float, float]
    torque_to_thrust_ratio_m: float
    ctrl_range: tuple[float, float]
    motor_tau_up_s: float
    motor_tau_down_s: float

    @property
    def rotor_positions_flu_m(self) -> np.ndarray:
        arm_xy = self.arm_length_m / math.sqrt(2.0)
        z_pos = self.motor_offset_z_m
        return np.asarray(
            [
                [arm_xy, arm_xy, z_pos],
                [arm_xy, -arm_xy, z_pos],
                [-arm_xy, -arm_xy, z_pos],
                [-arm_xy, arm_xy, z_pos],
            ],
            dtype=np.float64,
        )

    @property
    def torque_coeffs(self) -> np.ndarray:
        return TORQUE_SIGN_PATTERN * self.torque_to_thrust_ratio_m

    @property
    def single_rotor_max_thrust_n(self) -> float:
        return self.thrust_from_omega(self.ctrl_range[1])

    @property
    def max_total_thrust_n(self) -> float:
        return 4.0 * self.single_rotor_max_thrust_n

    def thrust_from_omega(self, omega_value: float) -> float:
        c0_value, c1_value, c2_value = self.thrust_curve_coeffs
        return c0_value + c1_value * omega_value + c2_value * omega_value**2

    def omega_from_thrust(self, thrust_value: float) -> float:
        c0_value, c1_value, c2_value = self.thrust_curve_coeffs
        adjusted_thrust = thrust_value - c0_value
        if adjusted_thrust < 0.0:
            raise ValueError("Thrust value must be greater than or equal to c0.")
        if abs(c2_value) <= 1e-12:
            if c1_value <= 0.0:
                raise ValueError("Linear thrust curve coefficient must stay positive.")
            return adjusted_thrust / c1_value
        discriminant = c1_value**2 + 4.0 * c2_value * adjusted_thrust
        if discriminant < 0.0:
            raise ValueError("Thrust curve discriminant became negative.")
        return (-c1_value + math.sqrt(discriminant)) / (2.0 * c2_value)

    @property
    def hover_guess(self) -> float:
        hover_thrust_n = self.mass_kg * 9.81 / 4.0
        return self.omega_from_thrust(hover_thrust_n)


def _clamp(value: float, lower: float, upper: float) -> float:
    return float(min(max(value, lower), upper))


def _sample_mass_kg(rng: random.Random) -> float:
    mass_min_kg = 0.02
    mass_max_kg = 5.0
    scale_value = rng.uniform(mass_min_kg ** (1.0 / 3.0), mass_max_kg ** (1.0 / 3.0))
    return float(scale_value**3)


def _sample_mass_size_scale(rng: random.Random) -> float:
    random_offset = _clamp(rng.gauss(-0.1, 0.1), -0.6, 0.6)
    if random_offset < 0.0:
        return float(1.0 / (1.0 - random_offset))
    return float(1.0 + random_offset)


def _sample_arm_length_m(mass_kg: float, mass_size_scale: float) -> float:
    return float(mass_kg ** (1.0 / 3.0) / (mass_size_scale * CRAZYFLIE_MASS_SIZE_RATIO))


def _build_thrust_curve_coeffs(
    single_rotor_max_thrust_n: float,
    baseline_coeffs: np.ndarray = NORMALIZED_CRAZYFLIE_CF_COEFFS,
) -> tuple[float, float, float]:
    scaled_coeffs = baseline_coeffs * single_rotor_max_thrust_n
    return tuple(float(value) for value in scaled_coeffs)


def validate_airframe_sample(sample: AirframeSample, tolerance: float = 1e-9) -> None:
    positions = sample.rotor_positions_flu_m
    radii = np.linalg.norm(positions[:, :2], axis=1)
    max_omega_value = float(sample.ctrl_range[1])
    _, c1_value, c2_value = sample.thrust_curve_coeffs
    if positions.shape != (4, 3):
        raise ValueError(f"Expected 4 rotor positions, got {positions.shape}")
    if not np.allclose(positions[0], -positions[2], atol=tolerance):
        raise ValueError("Rotor positions do not satisfy p0 = -p2.")
    if not np.allclose(positions[1], -positions[3], atol=tolerance):
        raise ValueError("Rotor positions do not satisfy p1 = -p3.")
    if not np.allclose(radii, radii[0], atol=tolerance):
        raise ValueError("Rotor positions do not satisfy equal-radius constraint.")
    for first_index in range(4):
        for second_index in range(first_index + 1, 4):
            distance = float(np.linalg.norm(positions[first_index] - positions[second_index]))
            if distance <= 2.0 * sample.rotor_radius_m:
                raise ValueError("Rotor radius violates collision constraint.")
    if sample.body_radius_m + sample.rotor_radius_m >= sample.arm_length_m:
        raise ValueError("Body radius and rotor radius exceed arm length budget.")
    if sample.ctrl_range[0] != 0.0 or sample.ctrl_range[1] <= sample.ctrl_range[0]:
        raise ValueError(f"Invalid actuator ctrlrange: {sample.ctrl_range}")
    if not math.isclose(max_omega_value, 1.0, rel_tol=0.0, abs_tol=tolerance):
        raise ValueError("Teacher generator requires normalized omega ctrl_max = 1.")
    if c1_value <= 0.0 or c2_value < 0.0:
        raise ValueError("Thrust curve coefficients must satisfy c1 > 0 and c2 >= 0.")
    if sample.thrust_from_omega(0.0) < -tolerance:
        raise ValueError("Thrust curve must not produce negative thrust at zero omega.")
    if sample.thrust_from_omega(max_omega_value) <= sample.thrust_from_omega(0.0):
        raise ValueError("Thrust curve must increase over the valid omega range.")
    derivative_at_upper = c1_value + 2.0 * c2_value * max_omega_value
    if derivative_at_upper <= 0.0:
        raise ValueError("Thrust curve derivative must stay positive up to ctrl_max.")
    if not np.all(np.sign(sample.torque_coeffs) == TORQUE_SIGN_PATTERN):
        raise ValueError("Torque sign pattern must follow [-,+,-,+].")
    if sample.hover_guess <= 0.0 or sample.hover_guess >= max_omega_value:
        raise ValueError("Hover omega must lie strictly within ctrlrange.")


def sample_airframe(
    rng: random.Random,
    variant_index: int,
    prefix: str = DEFAULT_PREFIX,
    template_id: str = DEFAULT_TEMPLATE_ID,
) -> AirframeSample:
    mass_kg = _sample_mass_kg(rng)
    thrust_to_weight_ratio = rng.uniform(1.5, 5.0)
    mass_size_scale = _sample_mass_size_scale(rng)
    arm_length_m = _sample_arm_length_m(mass_kg, mass_size_scale)
    rotor_radius_upper = min(0.09, arm_length_m / math.sqrt(2.0) - 0.01)
    rotor_radius_lower = min(max(0.008, arm_length_m * 0.12), rotor_radius_upper - 1e-4)
    rotor_radius_m = rng.uniform(rotor_radius_lower, rotor_radius_upper)
    body_radius_upper = min(0.11, arm_length_m - rotor_radius_m - 0.02)
    body_radius_lower = min(max(0.012, arm_length_m * 0.14), body_radius_upper - 1e-4)
    body_radius_m = rng.uniform(body_radius_lower, body_radius_upper)
    body_height_m = rng.uniform(max(0.025, arm_length_m * 0.16), min(0.07, arm_length_m * 0.34))
    arm_radius_m = rng.uniform(max(0.006, arm_length_m * 0.03), min(0.016, arm_length_m * 0.07))
    single_rotor_max_thrust_n = mass_kg * 9.81 * thrust_to_weight_ratio / 4.0
    thrust_curve_coeffs = _build_thrust_curve_coeffs(single_rotor_max_thrust_n=single_rotor_max_thrust_n)
    torque_to_inertia_ratio = rng.uniform(40.0, 1200.0)
    single_rotor_max_torque_nm = single_rotor_max_thrust_n * math.sqrt(2.0) * arm_length_m
    inertia_xx_yy = single_rotor_max_torque_nm / torque_to_inertia_ratio
    inertia_diag_kgm2 = (
        float(max(inertia_xx_yy, 1e-6)),
        float(max(inertia_xx_yy, 1e-6)),
        float(max(1.832 * inertia_xx_yy, inertia_xx_yy + 1e-6)),
    )
    torque_to_thrust_ratio_m = rng.uniform(0.005, 0.05)
    motor_tau_up_s = rng.uniform(0.03, 0.1)
    motor_tau_down_s = rng.uniform(0.03, 0.3)
    spawn_height_m = rng.uniform(0.35, 0.55)
    variant_id = f"{prefix}_{variant_index:04d}"
    sample = AirframeSample(
        template_id=template_id,
        variant_id=variant_id,
        model_name=variant_id,
        body_name=DEFAULT_BODY_NAME,
        timestep=0.002,
        spawn_height_m=spawn_height_m,
        mass_kg=mass_kg,
        inertia_diag_kgm2=inertia_diag_kgm2,
        center_of_mass_flu_m=(0.0, 0.0, 0.0),
        arm_length_m=arm_length_m,
        mass_size_scale=mass_size_scale,
        rotor_radius_m=rotor_radius_m,
        body_radius_m=body_radius_m,
        body_height_m=body_height_m,
        arm_radius_m=arm_radius_m,
        motor_offset_z_m=0.0,
        thrust_to_weight_ratio=thrust_to_weight_ratio,
        torque_to_inertia_ratio=torque_to_inertia_ratio,
        thrust_curve_coeffs=thrust_curve_coeffs,
        torque_to_thrust_ratio_m=torque_to_thrust_ratio_m,
        ctrl_range=(0.0, 1.0),
        motor_tau_up_s=motor_tau_up_s,
        motor_tau_down_s=motor_tau_down_s,
    )
    validate_airframe_sample(sample)
    return sample
