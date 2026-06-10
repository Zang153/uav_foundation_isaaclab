"""Evaluate a teacher checkpoint on fixed benchmark trajectories."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate teacher policy on IsaacLab benchmark tasks.")
    parser.add_argument("--checkpoint-path", type=Path, default=None)
    parser.add_argument("--teacher-dir", type=Path, default=None)
    parser.add_argument("--tasks", type=str, default="all")
    parser.add_argument("--episodes-per-task", type=int, default=4)
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--max-episode-steps", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--accept-min-score", type=float, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    from isaaclab.app import AppLauncher

    app_launcher = AppLauncher(headless=True)
    simulation_app = app_launcher.app
    try:
        from uav_foundation_isaaclab.cli._teacher_bench_common import (
            load_teacher_for_bench,
            parse_task_names,
            resolve_checkpoint_path,
        )
        from uav_foundation_isaaclab.training.teacher import evaluate_teacher_benchmarks

        checkpoint_path = resolve_checkpoint_path(checkpoint_path=args.checkpoint_path, teacher_dir=args.teacher_dir)
        agent, _checkpoint, usd_path, task_config, variant_id = load_teacher_for_bench(
            checkpoint_path=checkpoint_path,
            device=args.device,
        )
        metrics = evaluate_teacher_benchmarks(
            agent=agent,
            usd_path=usd_path,
            variant_id=variant_id,
            task_config=task_config,
            device=args.device,
            num_envs=args.num_envs,
            episodes_per_task=args.episodes_per_task,
            env_steps=int(_checkpoint.get("env_step", 0)),
            accept_min_score=args.accept_min_score,
            seed=args.seed,
            tasks=parse_task_names(args.tasks),
            max_episode_steps=args.max_episode_steps,
        )
        print(json.dumps(metrics.to_dict(), indent=2, sort_keys=True), flush=True)
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        simulation_app.close()


if __name__ == "__main__":
    main()
