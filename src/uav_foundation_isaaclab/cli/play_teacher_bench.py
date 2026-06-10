"""Play teacher benchmark tasks in the Isaac Sim GUI with trajectory markers."""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import replace
from pathlib import Path

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize teacher policy on IsaacLab benchmark tasks.")
    parser.add_argument("--checkpoint-path", type=Path, default=None)
    parser.add_argument("--teacher-dir", type=Path, default=None)
    parser.add_argument("--tasks", type=str, default="all")
    parser.add_argument("--steps-per-task", type=int, default=None)
    parser.add_argument("--trail-length", type=int, default=400)
    parser.add_argument("--route-stride", type=int, default=24)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--headless", action="store_true", default=False)
    parser.add_argument("--no-headless", dest="headless", action="store_false")
    return parser.parse_args()


def _select_actor_obs(observations) -> torch.Tensor:
    if isinstance(observations, dict):
        if "actor" in observations:
            return observations["actor"]
        for value in observations.values():
            if isinstance(value, torch.Tensor):
                return value
    if isinstance(observations, torch.Tensor):
        return observations
    raise TypeError(f"Unexpected observation type: {type(observations)}")


def _make_markers():
    import isaaclab.sim as sim_utils
    from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg

    marker_cfg = VisualizationMarkersCfg(
        prim_path="/World/Visuals/teacher_bench",
        markers={
            "reference": sim_utils.SphereCfg(
                radius=0.025,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.05, 0.75, 1.0)),
            ),
            "trail": sim_utils.SphereCfg(
                radius=0.025,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.35, 0.05)),
            ),
            "target": sim_utils.SphereCfg(
                radius=0.06,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.9, 0.05)),
            ),
        },
    )
    return VisualizationMarkers(marker_cfg)


def _update_markers(markers, *, reference_points: torch.Tensor, trail_points: list[torch.Tensor], target: torch.Tensor) -> None:
    if not trail_points:
        trail = target.reshape(1, 3)
    else:
        trail = torch.stack(trail_points, dim=0)
    translations = torch.cat([reference_points, trail, target.reshape(1, 3)], dim=0)
    marker_indices = torch.cat(
        [
            torch.zeros(reference_points.shape[0], dtype=torch.long),
            torch.ones(trail.shape[0], dtype=torch.long),
            torch.full((1,), 2, dtype=torch.long),
        ],
        dim=0,
    )
    markers.visualize(translations=translations, marker_indices=marker_indices)


def main() -> None:
    args = parse_args()

    from isaaclab.app import AppLauncher

    app_launcher = AppLauncher(headless=args.headless)
    simulation_app = app_launcher.app
    try:
        from isaaclab.envs import ManagerBasedRLEnv, ViewerCfg

        from uav_foundation_isaaclab.airframes.spec import AirframeSpec
        from uav_foundation_isaaclab.cli._teacher_bench_common import (
            load_teacher_for_bench,
            parse_task_names,
            resolve_checkpoint_path,
        )
        from uav_foundation_isaaclab.envs.teacher.benchmarks import build_benchmark_reference, resolve_benchmark_total_steps
        from uav_foundation_isaaclab.envs.teacher.env_cfg import build_teacher_env_cfg

        checkpoint_path = resolve_checkpoint_path(checkpoint_path=args.checkpoint_path, teacher_dir=args.teacher_dir)
        agent, _checkpoint, usd_path, task_config, _variant_id = load_teacher_for_bench(
            checkpoint_path=checkpoint_path,
            device=args.device,
        )
        spec = AirframeSpec.from_usd(usd_path)
        markers = _make_markers()
        for task_index, task_name in enumerate(parse_task_names(args.tasks)):
            bench_cfg = replace(task_config, benchmark_task=task_name)
            env_cfg = build_teacher_env_cfg(spec, num_envs=1, device=args.device, task_config=bench_cfg)
            env_cfg.viewer = ViewerCfg(
                eye=(-2.4, -2.4, 1.4),
                lookat=(0.0, 0.0, 0.9),
                origin_type="asset_root",
                env_index=0,
                asset_name="robot",
            )
            env_cfg.sim.render.rendering_mode = "quality"
            env = ManagerBasedRLEnv(cfg=env_cfg)
            try:
                observations, _extras = env.reset(seed=args.seed + task_index)
                obs = _select_actor_obs(observations).to(agent.device)
                command = env.command_manager.get_term("teacher_reference")
                reference = getattr(command, "benchmark_reference", None)
                if reference is None:
                    reference = build_benchmark_reference(
                        task_name,
                        target_pos=bench_cfg.target_pos,
                        control_dt=bench_cfg.control_dt,
                        device=torch.device(args.device),
                        config=bench_cfg,
                    )
                route_stride = max(int(args.route_stride), 1)
                reference_points = reference.p_ref[::route_stride].detach().to(agent.device)
                reference_points = reference_points + env.scene.env_origins[0].to(agent.device).unsqueeze(0)
                max_steps = args.steps_per_task if args.steps_per_task is not None else resolve_benchmark_total_steps(bench_cfg)
                trail: deque[torch.Tensor] = deque(maxlen=max(int(args.trail_length), 1))
                print(f"[bench-play] task={task_name} steps={max_steps}")
                for _step in range(int(max_steps)):
                    with torch.no_grad():
                        action = agent.select_action(obs, deterministic=True)
                    observations, _reward, terminated, truncated, _extras = env.step(action)
                    obs = _select_actor_obs(observations).to(agent.device)
                    robot_pos = env.scene["robot"].data.root_pos_w[0].detach().to(agent.device)
                    target = env.command_manager.get_command("teacher_reference")[0, 0:3].detach().to(agent.device)
                    trail.append(robot_pos)
                    _update_markers(markers, reference_points=reference_points, trail_points=list(trail), target=target)
                    if bool((terminated | truncated)[0].item()):
                        observations, _extras = env.reset(seed=args.seed + task_index)
                        obs = _select_actor_obs(observations).to(agent.device)
                        trail.clear()
            finally:
                env.close()
    finally:
        simulation_app.close()


if __name__ == "__main__":
    main()
