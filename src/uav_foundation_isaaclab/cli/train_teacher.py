"""Train a single SAC teacher on one airframe USD with high vec count.

This script must be launched from the isaaclab conda env. It boots a
``SimulationApp`` first (Isaac Sim requirement), then constructs the
``TeacherEnvCfg`` and trains.

Example:
    python -m uav_foundation_isaaclab.cli.train_teacher \
        --usd-path artifacts/airframes/smoke/teacher_uav_random_0000.usd \
        --num-envs 128 --total-env-steps 1000000 --device cuda:0
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import shutil


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a single SAC teacher.")
    parser.add_argument("--usd-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/checkpoints/teachers"))
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument("--total-env-steps", type=int, default=1_000_000)
    parser.add_argument("--learning-starts", type=int, default=10_000)
    parser.add_argument("--update-every", type=int, default=1)
    parser.add_argument("--updates-per-step", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--replay-capacity", type=int, default=1_000_000)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--headless", action="store_true", default=True)
    parser.add_argument("--no-headless", dest="headless", action="store_false")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episode-len", type=int, default=500)
    parser.add_argument("--log-every", type=int, default=1000)
    parser.add_argument("--save-every", type=int, default=100_000)
    parser.add_argument("--eval-interval", type=int, default=10_000)
    parser.add_argument("--eval-envs", type=int, default=16)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--eval-task", choices=["recovery", "tracking", "both"], default="both")
    parser.add_argument("--accept-min-return", type=float, default=300.0)
    parser.add_argument("--keep-step-checkpoints", type=int, default=2)
    parser.add_argument("--compile", type=str, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--task-mix", type=float, default=0.5)
    parser.add_argument("--target-pos", type=float, nargs=3, metavar=("X", "Y", "Z"), default=None)
    parser.add_argument("--init-guidance-prob", type=float, default=None)
    parser.add_argument("--init-max-position-factor", type=float, default=None)
    parser.add_argument("--init-max-angle-rad", type=float, default=None)
    parser.add_argument("--init-max-linear-velocity", type=float, default=None)
    parser.add_argument("--init-max-angular-velocity", type=float, default=None)
    parser.add_argument("--max-position-factor", type=float, default=None)
    parser.add_argument("--max-linear-velocity", type=float, default=None)
    parser.add_argument("--max-angular-velocity", type=float, default=None)
    return parser.parse_args()


def build_task_config(args: argparse.Namespace):
    from uav_foundation_isaaclab.envs.task import TeacherTaskConfig

    task_cfg = TeacherTaskConfig(
        max_episode_steps=int(args.episode_len),
        tracking_probability=float(args.task_mix),
    )
    overrides: dict[str, object] = {}
    if args.target_pos is not None:
        overrides["target_pos"] = tuple(float(value) for value in args.target_pos)
    for arg_name, field_name in (
        ("init_guidance_prob", "init_guidance_prob"),
        ("init_max_position_factor", "init_max_position_factor"),
        ("init_max_angle_rad", "init_max_angle_rad"),
        ("init_max_linear_velocity", "init_max_linear_velocity"),
        ("init_max_angular_velocity", "init_max_angular_velocity"),
        ("max_position_factor", "max_position_factor"),
        ("max_linear_velocity", "max_linear_velocity"),
        ("max_angular_velocity", "max_angular_velocity"),
    ):
        value = getattr(args, arg_name)
        if value is not None:
            overrides[field_name] = float(value)
    return replace(task_cfg, **overrides) if overrides else task_cfg


def main() -> None:
    args = parse_args()

    from isaaclab.app import AppLauncher

    app_launcher = AppLauncher(headless=args.headless)
    simulation_app = app_launcher.app

    import torch

    from isaaclab.envs import ManagerBasedRLEnv

    from uav_foundation_isaaclab.airframes.spec import AirframeSpec
    from uav_foundation_isaaclab.envs.task import TeacherTaskConfig
    from uav_foundation_isaaclab.envs.teacher.env_cfg import build_teacher_env_cfg
    from uav_foundation_isaaclab.rl.sac import SACAgent, SACConfig
    from uav_foundation_isaaclab.rl.replay_buffer import ReplayBuffer
    from uav_foundation_isaaclab.training.teacher import train_teacher

    spec = AirframeSpec.from_usd(args.usd_path)
    print(f"[uav] loaded spec: variant={spec.variant_id} mass={spec.mass_kg:.3f}kg arm={spec.arm_length_m*100:.1f}cm")
    task_cfg = build_task_config(args)
    print(
        "[uav] task config: "
        f"task_mix={task_cfg.tracking_probability:.2f} "
        f"init_guidance_prob={task_cfg.init_guidance_prob:.2f} "
        f"init_pos_factor={task_cfg.init_max_position_factor:.2f} "
        f"init_angle={task_cfg.init_max_angle_rad:.3f} "
        f"init_lin_vel={task_cfg.init_max_linear_velocity:.2f} "
        f"init_ang_vel={task_cfg.init_max_angular_velocity:.2f}"
    )
    env_cfg = build_teacher_env_cfg(
        spec,
        num_envs=args.num_envs,
        device=args.device,
        task_config=task_cfg,
    )
    env_cfg.sim.render.rendering_mode = "balanced" if args.headless else "quality"
    print(f"[uav] building env num_envs={args.num_envs}")
    env = ManagerBasedRLEnv(cfg=env_cfg)
    print(f"[uav] env ready: num_envs={env.num_envs} device={env.device}")

    obs_dim = task_cfg.obs_dim
    act_dim = task_cfg.act_dim
    device = torch.device(args.device)
    sac_cfg = SACConfig(compile=args.compile)
    agent = SACAgent(obs_dim=obs_dim, act_dim=act_dim, device=device, config=sac_cfg)
    replay = ReplayBuffer(capacity=args.replay_capacity, obs_dim=obs_dim, act_dim=act_dim, device=device)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    teacher_dir = args.output_dir / spec.variant_id
    if teacher_dir.exists() and any(
        (teacher_dir / name).exists()
        for name in ("best.pt", "final.pt", "latest.pt", "best_eval.json", "eval_history.jsonl")
    ):
        if not args.overwrite:
            raise SystemExit(
                f"teacher output already exists: {teacher_dir}. "
                "Pass --overwrite to replace this teacher run, or choose a new --output-dir."
            )
        for path in teacher_dir.glob("step_*.pt"):
            path.unlink(missing_ok=True)
        for name in ("best.pt", "final.pt", "latest.pt", "best_eval.json", "eval_history.jsonl", "usd_path.txt"):
            (teacher_dir / name).unlink(missing_ok=True)
        bench_video_dir = teacher_dir / "benchmark_videos"
        if bench_video_dir.is_dir():
            shutil.rmtree(bench_video_dir)
    teacher_dir.mkdir(parents=True, exist_ok=True)
    (teacher_dir / "usd_path.txt").write_text(str(Path(args.usd_path).resolve()))
    train_teacher(
        env=env,
        agent=agent,
        replay=replay,
        total_env_steps=args.total_env_steps,
        learning_starts=args.learning_starts,
        update_every=args.update_every,
        updates_per_step=args.updates_per_step,
        batch_size=args.batch_size,
        log_every=args.log_every,
        save_every=args.save_every,
        eval_interval=args.eval_interval,
        eval_envs=args.eval_envs,
        eval_episodes=args.eval_episodes,
        eval_task=args.eval_task,
        accept_min_return=args.accept_min_return,
        keep_step_checkpoints=args.keep_step_checkpoints,
        variant_id=spec.variant_id,
        usd_path=args.usd_path,
        task_config=task_cfg,
        sac_config=sac_cfg,
        save_dir=teacher_dir,
        seed=args.seed,
    )

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
