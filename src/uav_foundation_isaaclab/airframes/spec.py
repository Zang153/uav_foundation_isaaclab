"""Load airframe physical parameters from a generated USD.

The USD writer (`uav_foundation_isaaclab.airframes.usd`) stamps the full
``AirframeSample`` record into customData so we can reconstruct it without a
re-sampling roundtrip. This loader avoids any geometric inspection — all spec
values come from customData.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .sampling import AirframeSample


@dataclass(frozen=True)
class AirframeSpec:
    sample: AirframeSample
    usd_path: Path

    @property
    def variant_id(self) -> str:
        return self.sample.variant_id

    @property
    def body_name(self) -> str:
        return self.sample.body_name

    @property
    def mass_kg(self) -> float:
        return self.sample.mass_kg

    @property
    def inertia_diag_kgm2(self) -> tuple[float, float, float]:
        return self.sample.inertia_diag_kgm2

    @property
    def arm_length_m(self) -> float:
        return self.sample.arm_length_m

    @property
    def hover_guess(self) -> float:
        return self.sample.hover_guess

    @property
    def ctrl_range(self) -> tuple[float, float]:
        return self.sample.ctrl_range

    @property
    def thrust_curve_coeffs(self) -> tuple[float, float, float]:
        return self.sample.thrust_curve_coeffs

    @property
    def torque_coeffs(self):
        return self.sample.torque_coeffs

    @property
    def rotor_positions_flu_m(self):
        return self.sample.rotor_positions_flu_m

    @property
    def motor_tau_up_s(self) -> float:
        return self.sample.motor_tau_up_s

    @property
    def motor_tau_down_s(self) -> float:
        return self.sample.motor_tau_down_s

    @classmethod
    def from_usd(cls, usd_path: str | Path) -> "AirframeSpec":
        try:
            from pxr import Usd
        except ImportError as exc:
            raise ImportError(
                "Loading USD specs requires `pxr` (Isaac Sim or `pip install usd-core`)."
            ) from exc
        import json
        usd_path = Path(usd_path)
        stage = Usd.Stage.Open(str(usd_path))
        if stage is None:
            raise FileNotFoundError(f"Cannot open USD stage: {usd_path}")
        prim = stage.GetPrimAtPath("/World/uav")
        if not prim.IsValid():
            raise ValueError(f"USD {usd_path} does not contain /World/uav")
        sample_json = prim.GetCustomDataByKey("uav_foundation:airframe_sample_json")
        if not sample_json:
            raise ValueError(f"USD {usd_path} missing customData uav_foundation:airframe_sample_json")
        sample_data = json.loads(sample_json)
        sample = _sample_from_dict(sample_data)
        return cls(sample=sample, usd_path=usd_path.resolve())


def _sample_from_dict(data) -> AirframeSample:
    def _t(name: str):
        v = data[name]
        return tuple(float(x) for x in v) if isinstance(v, (list, tuple)) else v

    return AirframeSample(
        template_id=str(data["template_id"]),
        variant_id=str(data["variant_id"]),
        model_name=str(data["model_name"]),
        body_name=str(data["body_name"]),
        timestep=float(data["timestep"]),
        spawn_height_m=float(data["spawn_height_m"]),
        mass_kg=float(data["mass_kg"]),
        inertia_diag_kgm2=_t("inertia_diag_kgm2"),
        center_of_mass_flu_m=_t("center_of_mass_flu_m"),
        arm_length_m=float(data["arm_length_m"]),
        mass_size_scale=float(data["mass_size_scale"]),
        rotor_radius_m=float(data["rotor_radius_m"]),
        body_radius_m=float(data["body_radius_m"]),
        body_height_m=float(data["body_height_m"]),
        arm_radius_m=float(data["arm_radius_m"]),
        motor_offset_z_m=float(data["motor_offset_z_m"]),
        thrust_to_weight_ratio=float(data["thrust_to_weight_ratio"]),
        torque_to_inertia_ratio=float(data["torque_to_inertia_ratio"]),
        thrust_curve_coeffs=_t("thrust_curve_coeffs"),
        torque_to_thrust_ratio_m=float(data["torque_to_thrust_ratio_m"]),
        ctrl_range=_t("ctrl_range"),
        motor_tau_up_s=float(data["motor_tau_up_s"]),
        motor_tau_down_s=float(data["motor_tau_down_s"]),
    )
