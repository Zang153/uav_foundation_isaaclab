"""Benchmark: fixed airframe, 1M env_steps, sweep num_envs.

For each ``num_envs`` we time how long it takes to drive the env through ``total-env-steps``
total environment-step ticks while pushing transitions into a replay buffer. SAC updates
are skipped to isolate the simulator throughput (which is the dominant cost in the mjlab
baseline). A separate ``--with-updates`` flag includes them.

The output CSV is appended at ``--output``; one row per ``num_envs``.
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--usd-path", type=Path, required=True)
    parser.add_argument("--num-envs-list", type=int, nargs="+", default=[1, 64, 512, 1024, 4096])
    parser.add_argument("--total-env-steps", type=int, default=1_000_000)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--episode-len", type=int, default=500)
    parser.add_argument("--with-updates", action="store_true",
                        help="Include SAC updates in the timed loop.")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--output", type=Path, default=Path("artifacts/benchmarks/wall_time.csv"))
    parser.add_argument("--label", type=str, default="default")
    parser.add_argument("--warmup-steps", type=int, default=2000,
                        help="Untimed warmup ticks (per num_envs) to absorb first-iter compile cost.")
    return parser.parse_args()


def benchmark_one_num_envs(*, spec, num_envs: int, total_env_steps: int, device: str,
                           episode_len: int, with_updates: bool, batch_size: int,
                           warmup_steps: int) -> dict:
    import torch
    from isaaclab.envs import ManagerBasedRLEnv
    from uav_foundation_isaaclab.envs.task import TeacherTaskConfig
    from uav_foundation_isaaclab.envs.teacher.env_cfg import build_teacher_env_cfg
    from uav_foundation_isaaclab.rl.replay_buffer import ReplayBuffer
    from uav_foundation_isaaclab.rl.sac import SACAgent, SACConfig

    task_cfg = TeacherTaskConfig(max_episode_steps=episode_len)
    env_cfg = build_teacher_env_cfg(spec, num_envs=num_envs, device=device, task_config=task_cfg)
    env = ManagerBasedRLEnv(cfg=env_cfg)

    obs_dim = task_cfg.obs_dim
    act_dim = task_cfg.act_dim
    dev = torch.device(device)
    agent = SACAgent(obs_dim=obs_dim, act_dim=act_dim, device=dev,
                     config=SACConfig()) if with_updates else None
    replay = ReplayBuffer(capacity=max(2 * batch_size, 100_000), obs_dim=obs_dim,
                          act_dim=act_dim, device=dev) if with_updates else None

    observations, _ = env.reset(seed=0)
    obs = observations["actor"].to(dev)

    def random_action() -> torch.Tensor:
        return (torch.rand(num_envs, act_dim, device=dev) * 2.0 - 1.0)

    # warmup (untimed)
    warmup_remaining = warmup_steps
    while warmup_remaining > 0:
        action = random_action()
        next_observations, reward, terminated, truncated, _ = env.step(action)
        next_obs = next_observations["actor"].to(dev)
        if with_updates:
            replay.add_batch(obs, action, reward, next_obs, terminated, truncated)
            if replay.size >= batch_size:
                agent.update(replay.sample(batch_size))
        obs = next_obs
        warmup_remaining -= num_envs

    if device.startswith("cuda"):
        torch.cuda.synchronize()

    # timed loop
    env_step = 0
    t0 = time.time()
    while env_step < total_env_steps:
        action = random_action()
        next_observations, reward, terminated, truncated, _ = env.step(action)
        next_obs = next_observations["actor"].to(dev)
        if with_updates:
            replay.add_batch(obs, action, reward, next_obs, terminated, truncated)
            if replay.size >= batch_size:
                agent.update(replay.sample(batch_size))
        obs = next_obs
        env_step += num_envs
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elapsed = time.time() - t0

    env.close()

    return {
        "num_envs": num_envs,
        "env_steps": env_step,
        "wall_time_s": elapsed,
        "steps_per_s": env_step / max(elapsed, 1e-6),
        "with_updates": with_updates,
    }


def main() -> None:
    args = parse_args()
    from isaaclab.app import AppLauncher

    app_launcher = AppLauncher(headless=True)
    simulation_app = app_launcher.app

    from uav_foundation_isaaclab.airframes.spec import AirframeSpec
    spec = AirframeSpec.from_usd(args.usd_path)

    results: list[dict] = []
    for num_envs in args.num_envs_list:
        print(f"\n==== Benchmark: num_envs={num_envs} ====")
        try:
            result = benchmark_one_num_envs(
                spec=spec,
                num_envs=num_envs,
                total_env_steps=args.total_env_steps,
                device=args.device,
                episode_len=args.episode_len,
                with_updates=args.with_updates,
                batch_size=args.batch_size,
                warmup_steps=args.warmup_steps,
            )
        except Exception as exc:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            result = {"num_envs": num_envs, "env_steps": 0, "wall_time_s": float("nan"),
                      "steps_per_s": float("nan"), "with_updates": args.with_updates,
                      "error": repr(exc)}
        result["label"] = args.label
        result["variant_id"] = spec.variant_id
        results.append(result)
        print(result)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["label", "variant_id", "num_envs", "env_steps", "wall_time_s",
                  "steps_per_s", "with_updates", "error"]
    write_header = not args.output.exists()
    with args.output.open("a", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        for row in results:
            writer.writerow({k: row.get(k, "") for k in fieldnames})
    print(f"\nWrote {len(results)} rows to {args.output}")
    simulation_app.close()


if __name__ == "__main__":
    main()
