"""Native USD generator for parametric UAV airframes.

Produces a single-rigid-body articulation with FreeJoint root, four motor
``Xform`` sites at the rotor positions, plus visual props/arms/body. Mass and
inertia are written via ``UsdPhysics.MassAPI``; PhysxSchema attributes pin the
solver to a high-frequency configuration matching the mjlab baseline.

The output ``.usd`` files are consumed by ``uav_foundation_isaaclab`` directly:
they describe geometry + rigid-body + mass; control comes from torch-side
rotor wrench application (see ``envs.teacher_env``), so no USD ``actuator`` is
needed.

The full ``AirframeSample`` record is serialized as a JSON string under
``customData["uav_foundation:airframe_sample_json"]`` so downstream code can
reconstruct the spec without re-sampling. (USD customData rejects nested
list values, so JSON is the simplest robust container.)
"""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import json
import math

import numpy as np

from .sampling import AirframeSample


def _ensure_pxr():
    try:
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "Native USD generation requires `pxr` (provided by Isaac Sim or "
            "the `usd-core` pip package). Activate the isaaclab conda env or "
            "`pip install usd-core`."
        ) from exc


def _try_import_physx_schema():
    try:
        from pxr import PhysxSchema
        return PhysxSchema
    except ImportError:
        return None


def _diag_inertia_tensor_to_inertia(inertia_diag_kgm2: tuple[float, float, float]) -> tuple[float, float, float, float, float, float]:
    ixx, iyy, izz = inertia_diag_kgm2
    return (float(ixx), float(iyy), float(izz), 0.0, 0.0, 0.0)


def build_airframe_usd(sample: AirframeSample, out_path: str | Path) -> Path:
    """Materialize ``sample`` as a USD stage at ``out_path``.

    Layout (Z-up, FLU body frame):

    - ``/World``                  default prim
    - ``/World/uav``              Xform with RigidBodyAPI + MassAPI + FreeJoint root
    - ``/World/uav/body``         Cylinder visual (body)
    - ``/World/uav/arm{0..3}``    Cylinder visuals along each arm
    - ``/World/uav/prop{0..3}``   Cylinder visuals at rotor sites (visual only)
    - ``/World/uav/motor{0..3}``  Empty Xforms used as wrench application sites
    """
    _ensure_pxr()
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
    PhysxSchema = _try_import_physx_schema()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    stage = Usd.Stage.CreateNew(str(out_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())

    uav_path = "/World/uav"
    uav_xform = UsdGeom.Xform.Define(stage, uav_path)
    uav_prim = uav_xform.GetPrim()

    rigid_body_api = UsdPhysics.RigidBodyAPI.Apply(uav_prim)
    rigid_body_api.CreateRigidBodyEnabledAttr(True)

    mass_api = UsdPhysics.MassAPI.Apply(uav_prim)
    mass_api.CreateMassAttr(float(sample.mass_kg))
    mass_api.CreateCenterOfMassAttr(Gf.Vec3f(*[float(v) for v in sample.center_of_mass_flu_m]))
    mass_api.CreateDiagonalInertiaAttr(Gf.Vec3f(*[float(v) for v in sample.inertia_diag_kgm2]))
    mass_api.CreatePrincipalAxesAttr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))

    physx_rb = None
    if PhysxSchema is not None:
        physx_rb = PhysxSchema.PhysxRigidBodyAPI.Apply(uav_prim)
        physx_rb.CreateLinearDampingAttr(0.0)
        physx_rb.CreateAngularDampingAttr(0.0)
        physx_rb.CreateMaxLinearVelocityAttr(1000.0)
        physx_rb.CreateMaxAngularVelocityAttr(1000.0)
        physx_rb.CreateEnableGyroscopicForcesAttr(True)
        physx_rb.CreateSolverPositionIterationCountAttr(8)
        physx_rb.CreateSolverVelocityIterationCountAttr(2)
        physx_rb.CreateSleepThresholdAttr(0.0)
        physx_rb.CreateStabilizationThresholdAttr(0.0)
        physx_rb.CreateDisableGravityAttr(False)

    body = UsdGeom.Cylinder.Define(stage, f"{uav_path}/body")
    body.CreateAxisAttr(UsdGeom.Tokens.z)
    body.CreateRadiusAttr(float(sample.body_radius_m))
    body.CreateHeightAttr(float(sample.body_height_m))
    body.CreateDisplayColorAttr([Gf.Vec3f(0.18, 0.18, 0.22)])

    rotor_positions = sample.rotor_positions_flu_m
    arm_radius = float(sample.arm_radius_m)
    rotor_radius = float(sample.rotor_radius_m)
    for rotor_index, position in enumerate(rotor_positions):
        x, y, z = float(position[0]), float(position[1]), float(position[2])
        arm_length = math.sqrt(x * x + y * y + z * z)

        arm = UsdGeom.Cylinder.Define(stage, f"{uav_path}/arm{rotor_index}")
        arm.CreateAxisAttr(UsdGeom.Tokens.z)
        arm.CreateRadiusAttr(arm_radius)
        arm.CreateHeightAttr(arm_length)
        arm.CreateDisplayColorAttr([Gf.Vec3f(0.2, 0.2, 0.24)])
        arm_xform = UsdGeom.XformCommonAPI(arm)
        arm_xform.SetTranslate(Gf.Vec3d(x * 0.5, y * 0.5, z * 0.5))
        if arm_length > 1e-9:
            yaw = math.degrees(math.atan2(y, x))
            arm_xform.SetRotate(Gf.Vec3f(0.0, 90.0, yaw))

        prop = UsdGeom.Cylinder.Define(stage, f"{uav_path}/prop{rotor_index}")
        prop.CreateAxisAttr(UsdGeom.Tokens.z)
        prop.CreateRadiusAttr(rotor_radius)
        prop.CreateHeightAttr(0.006)
        prop.CreateDisplayColorAttr([Gf.Vec3f(0.08, 0.08, 0.08)])
        UsdGeom.XformCommonAPI(prop).SetTranslate(Gf.Vec3d(x, y, z))

        motor = UsdGeom.Xform.Define(stage, f"{uav_path}/motor{rotor_index}")
        UsdGeom.XformCommonAPI(motor).SetTranslate(Gf.Vec3d(x, y, z))

    custom_data = {
        "schema_version": 1,
        "frame_convention": "z_up_flu",
        "ctrl_range": [float(sample.ctrl_range[0]), float(sample.ctrl_range[1])],
        "thrust_curve_coeffs": [float(c) for c in sample.thrust_curve_coeffs],
        "torque_coeffs": [float(c) for c in sample.torque_coeffs],
        "torque_to_thrust_ratio_m": float(sample.torque_to_thrust_ratio_m),
        "rotor_positions_flu_m": [[float(c) for c in pos] for pos in sample.rotor_positions_flu_m],
        "motor_tau_up_s": float(sample.motor_tau_up_s),
        "motor_tau_down_s": float(sample.motor_tau_down_s),
        "hover_guess_omega": float(sample.hover_guess),
        "spawn_height_m": float(sample.spawn_height_m),
        "timestep_s": float(sample.timestep),
    }
    sample_data = {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(sample).items()}
    uav_prim.SetCustomDataByKey("uav_foundation:airframe_sample_json", json.dumps(sample_data))
    uav_prim.SetCustomDataByKey("uav_foundation:physics_json", json.dumps(custom_data))
    uav_prim.SetCustomDataByKey("uav_foundation:variant_id", sample.variant_id)

    stage.GetRootLayer().Save()
    return out_path


def build_airframe_batch(samples: list[AirframeSample], output_dir: str | Path) -> list[Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for sample in samples:
        out_path = output_dir / f"{sample.variant_id}.usd"
        paths.append(build_airframe_usd(sample, out_path))
    return paths
