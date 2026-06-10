"""Train recurrent student policy from accepted teachers.

Example:
    python -m uav_foundation_isaaclab.cli.train_student \
        --teacher-root artifacts/checkpoints/teachers \
        --output-dir artifacts/checkpoints/student \
        --total-epochs 1000 --rollout-envs-per-teacher 64 \
        --debug-teacher-limit 4 --device cuda:0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/checkpoints/student"))
    parser.add_argument("--manifest", type=Path, default=None,
                        help="Optional JSON manifest mapping variant_id -> usd_path.")
    parser.add_argument("--checkpoint-filename", type=str, default="best.pt")
    parser.add_argument("--debug-teacher-limit", type=int, default=None)
    parser.add_argument("--episodes-per-teacher", type=int, default=10)
    parser.add_argument("--rollout-envs-per-teacher", type=int, default=64)
    parser.add_argument("--offset-envs-per-teacher", type=int, default=None)
    parser.add_argument("--eval-episodes-for-offset", type=int, default=10)
    parser.add_argument("--steady-state-start-step", type=int, default=250)
    parser.add_argument("--steady-state-end-step", type=int, default=500)
    parser.add_argument("--teacher-forcing-epochs", type=int, default=10)
    parser.add_argument("--total-epochs", type=int, default=1000)
    parser.add_argument("--bptt-len", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--eval-interval-epochs", type=int, default=1)
    parser.add_argument("--eval-episodes-per-teacher", type=int, default=1)
    parser.add_argument("--solved-return", type=float, default=300.0)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--headless", action="store_true", default=True)
    parser.add_argument("--no-headless", dest="headless", action="store_false")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    from isaaclab.app import AppLauncher
    app_launcher = AppLauncher(headless=args.headless)
    simulation_app = app_launcher.app

    from uav_foundation_isaaclab.distill.config import StudentDistillConfig
    from uav_foundation_isaaclab.distill.teacher_bank import load_accepted_teacher_bank
    from uav_foundation_isaaclab.distill.trainer import train_student
    from uav_foundation_isaaclab.envs.task import TeacherTaskConfig

    config = StudentDistillConfig(
        teacher_root=args.teacher_root,
        output_dir=args.output_dir,
        debug_teacher_limit=args.debug_teacher_limit,
        episodes_per_teacher=args.episodes_per_teacher,
        rollout_envs_per_teacher=args.rollout_envs_per_teacher,
        offset_envs_per_teacher=args.offset_envs_per_teacher,
        eval_episodes_for_offset=args.eval_episodes_for_offset,
        steady_state_start_step=args.steady_state_start_step,
        steady_state_end_step=args.steady_state_end_step,
        teacher_forcing_epochs=args.teacher_forcing_epochs,
        total_epochs=args.total_epochs,
        bptt_len=args.bptt_len,
        batch_size=args.batch_size,
        hidden_dim=args.hidden_dim,
        lr=args.lr,
        grad_clip=args.grad_clip,
        eval_interval_epochs=args.eval_interval_epochs,
        eval_episodes_per_teacher=args.eval_episodes_per_teacher,
        solved_return=args.solved_return,
        device=args.device,
        seed=args.seed,
    )

    manifest_map: dict[str, str] | None = None
    if args.manifest is not None:
        with args.manifest.open() as fp:
            manifest_data = json.load(fp)
        manifest_map = {sample["variant_id"]: sample["usd_path"] for sample in manifest_data.get("samples", [])}

    task_cfg = TeacherTaskConfig()
    bank = load_accepted_teacher_bank(
        root=args.teacher_root,
        device=args.device,
        obs_dim=task_cfg.obs_dim,
        act_dim=task_cfg.act_dim,
        debug_teacher_limit=args.debug_teacher_limit,
        manifest=manifest_map,
        checkpoint_filename=args.checkpoint_filename,
        task_config=task_cfg,
    )
    train_student(config, bank=bank)
    simulation_app.close()


if __name__ == "__main__":
    main()
