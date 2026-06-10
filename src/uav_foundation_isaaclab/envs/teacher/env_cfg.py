"""End-to-end env config that ties MDP terms, scene, sim into ``ManagerBasedRLEnvCfg``.

Usage:
    spec = AirframeSpec.from_usd(usd_path)
    env_cfg = build_teacher_env_cfg(spec, num_envs=128, device="cuda:0")
    from isaaclab.envs import ManagerBasedRLEnv
    env = ManagerBasedRLEnv(cfg=env_cfg)
"""
from __future__ import annotations

from dataclasses import MISSING
from pathlib import Path

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg, ViewerCfg
from isaaclab.managers import (
    EventTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    RewardTermCfg,
    SceneEntityCfg,
    TerminationTermCfg,
)
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg, UsdFileCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass

from uav_foundation_isaaclab.airframes.spec import AirframeSpec
from uav_foundation_isaaclab.envs.task import TeacherTaskConfig, isaaclab_reward_weight_for_unscaled_returns
from uav_foundation_isaaclab.envs.teacher.benchmarks import resolve_benchmark_total_steps

from . import mdp
from .actions import TeacherRotorDynamicsAction, TeacherRotorDynamicsActionCfg


@configclass
class TeacherSceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.42, 0.44, 0.46)),
        debug_vis=False,
    )
    robot: RigidObjectCfg = MISSING

    dome_light = AssetBaseCfg(
        prim_path="/World/domeLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            color=(0.82, 0.88, 1.0),
            visible_in_primary_ray=True,
        ),
    )
    key_light = AssetBaseCfg(
        prim_path="/World/keyLight",
        spawn=sim_utils.DistantLightCfg(intensity=3000.0, color=(1.0, 0.95, 0.86)),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(4.0, -3.0, 6.0)),
    )


@configclass
class ActionsCfg:
    rotor_ctrl: TeacherRotorDynamicsActionCfg = MISSING


@configclass
class TeacherObsGroupCfg(ObservationGroupCfg):
    teacher_obs: ObservationTermCfg = MISSING

    def __post_init__(self) -> None:
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class ObservationsCfg:
    actor: TeacherObsGroupCfg = MISSING
    critic: TeacherObsGroupCfg = MISSING


@configclass
class CommandsCfg:
    teacher_reference: mdp.TeacherReferenceCommandCfg = MISSING


@configclass
class RewardsCfg:
    task: RewardTermCfg = MISSING


@configclass
class TerminationsCfg:
    out_of_bounds: TerminationTermCfg = MISSING
    time_out: TerminationTermCfg = MISSING


@configclass
class TeacherEnvCfg(ManagerBasedRLEnvCfg):
    scene: TeacherSceneCfg = MISSING
    observations: ObservationsCfg = MISSING
    actions: ActionsCfg = MISSING
    rewards: RewardsCfg = MISSING
    terminations: TerminationsCfg = MISSING
    commands: CommandsCfg = MISSING


def build_teacher_env_cfg(
    spec: AirframeSpec,
    *,
    num_envs: int,
    device: str = "cuda:0",
    env_spacing: float = 4.0,
    decimation: int = 10,
    physics_dt: float = 1.0 / 1000.0,
    episode_length_s: float | None = None,
    task_config: TeacherTaskConfig | None = None,
) -> TeacherEnvCfg:
    task_config = task_config or TeacherTaskConfig()
    if episode_length_s is None:
        episode_steps = resolve_benchmark_total_steps(task_config)
        episode_length_s = float(episode_steps) * physics_dt * decimation
    spawn_height = float(spec.sample.spawn_height_m)

    robot_cfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=UsdFileCfg(
            usd_path=str(Path(spec.usd_path).resolve()),
            activate_contact_sensors=False,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.0, 0.0, spawn_height),
            rot=(1.0, 0.0, 0.0, 0.0),
        ),
    )

    scene = TeacherSceneCfg(num_envs=num_envs, env_spacing=env_spacing, replicate_physics=True)
    scene.robot = robot_cfg

    actions = ActionsCfg(
        rotor_ctrl=TeacherRotorDynamicsActionCfg(
            asset_name="robot",
            spec=spec,
            class_type=TeacherRotorDynamicsAction,
        )
    )

    obs_term = ObservationTermCfg(
        func=mdp.teacher_observation_vector,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    actor_group = TeacherObsGroupCfg(teacher_obs=obs_term)
    critic_group = TeacherObsGroupCfg(teacher_obs=obs_term)
    observations = ObservationsCfg(actor=actor_group, critic=critic_group)

    commands = CommandsCfg(
        teacher_reference=mdp.TeacherReferenceCommandCfg(
            asset_name="robot",
            task_config=task_config,
            arm_length_m=float(spec.arm_length_m),
            hover_omega=float(spec.hover_guess),
            ctrl_range=tuple(spec.ctrl_range),
            resampling_time_range=(episode_length_s, episode_length_s),
            class_type=mdp.TeacherReferenceCommand,
        )
    )

    rewards = RewardsCfg(
        task=RewardTermCfg(
            func=mdp.teacher_reward,
            weight=isaaclab_reward_weight_for_unscaled_returns(task_config.control_dt),
            params={"task_config": task_config, "asset_cfg": SceneEntityCfg("robot")},
        )
    )

    terminations = TerminationsCfg(
        out_of_bounds=TerminationTermCfg(
            func=mdp.teacher_terminated,
            params={
                "task_config": task_config,
                "arm_length_m": float(spec.arm_length_m),
                "asset_cfg": SceneEntityCfg("robot"),
            },
        ),
        time_out=TerminationTermCfg(
            func=lambda env: env.episode_length_buf >= env.max_episode_length,
            time_out=True,
        ),
    )

    sim_cfg = SimulationCfg(
        dt=physics_dt,
        device=device,
        render_interval=decimation,
    )
    viewer_cfg = ViewerCfg(
        eye=(6.0, 6.0, 4.0),
        lookat=(0.0, 0.0, 0.8),
        origin_type="world",
    )

    cfg = TeacherEnvCfg(
        viewer=viewer_cfg,
        decimation=decimation,
        episode_length_s=episode_length_s,
        sim=sim_cfg,
        scene=scene,
        observations=observations,
        actions=actions,
        rewards=rewards,
        terminations=terminations,
        commands=commands,
    )
    return cfg
