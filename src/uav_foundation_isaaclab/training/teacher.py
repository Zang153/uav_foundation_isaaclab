"""SAC training loop driving a vectorized Isaac Lab env.

Backend-agnostic: the loop only needs ``env.reset()``, ``env.step(action)``,
and ``env.observation_space`` semantics already exposed by ``ManagerBasedRLEnv``
(observations dict with "actor" group, reward, terminated, truncated, info).
"""
from __future__ import annotations

from pathlib import Path
import time

from dataclasses import replace
import torch

from uav_foundation_isaaclab.envs.task import TeacherTaskConfig
from uav_foundation_isaaclab.envs.teacher.benchmarks import BENCHMARK_TASK_NAMES
from uav_foundation_isaaclab.rl.sac import SACConfig
from uav_foundation_isaaclab.training.teacher_checkpoint import prune_step_checkpoints, save_teacher_checkpoint
from uav_foundation_isaaclab.training.teacher_eval import (
    TeacherBenchmarkEvalMetrics,
    TeacherEvalMetrics,
    append_eval_history,
    is_better_eval,
    write_best_eval,
)


DEFAULT_EVAL_INTERVAL = 10_000
DEFAULT_EVAL_EPISODES = 20
DEFAULT_EVAL_ENVS = 16
DEFAULT_EVAL_TASK = "both"
DEFAULT_ACCEPT_MIN_RETURN = 300.0


def _select_actor_obs(observations) -> torch.Tensor:
    if isinstance(observations, dict):
        if "actor" in observations:
            return observations["actor"]
        for k, v in observations.items():
            if isinstance(v, torch.Tensor):
                return v
    if isinstance(observations, torch.Tensor):
        return observations
    raise TypeError(f"Unexpected observation type: {type(observations)}")


def _agent_alpha_value(agent: object) -> float:
    alpha = getattr(agent, "alpha", None)
    if isinstance(alpha, torch.Tensor):
        return float(alpha.detach().cpu().item())
    log_alpha = getattr(agent, "log_alpha", None)
    if isinstance(log_alpha, torch.Tensor):
        return float(log_alpha.detach().exp().cpu().item())
    if hasattr(log_alpha, "item"):
        return float(log_alpha.item())
    return float("nan")


def train_teacher(
    *,
    env,
    agent,
    replay,
    total_env_steps: int,
    learning_starts: int = 10_000,
    update_every: int = 1,
    updates_per_step: int | None = None,
    batch_size: int = 8192,
    log_every: int = 1000,
    save_every: int = 100_000,
    eval_interval: int = DEFAULT_EVAL_INTERVAL,
    eval_envs: int = DEFAULT_EVAL_ENVS,
    eval_episodes: int = DEFAULT_EVAL_EPISODES,
    eval_task: str = DEFAULT_EVAL_TASK,
    accept_min_return: float = DEFAULT_ACCEPT_MIN_RETURN,
    keep_step_checkpoints: int = 2,
    variant_id: str = "teacher",
    usd_path: str | Path | None = None,
    task_config: TeacherTaskConfig | None = None,
    sac_config: SACConfig | None = None,
    save_dir: Path | None = None,
    seed: int | None = None,
) -> dict:
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
    device = agent.device
    observations, _ = env.reset(seed=seed)
    obs = _select_actor_obs(observations).to(device)

    env_step = 0
    update_step = 0
    next_log = log_every
    next_save = save_every
    next_eval = eval_interval
    rolling_return = 0.0
    rolling_steps = 0
    t0 = time.time()
    last_log_steps = 0
    last_log_time = t0
    best_metrics: dict[str, object] | None = None
    last_eval_step: int | None = None
    recent_episode_returns = torch.zeros(int(env.num_envs), dtype=torch.float32, device=device)
    recent_episode_lengths = torch.zeros(int(env.num_envs), dtype=torch.float32, device=device)
    recent_completed_returns: list[float] = []
    recent_completed_lengths: list[float] = []
    task_config = task_config or TeacherTaskConfig()
    sac_config = sac_config or getattr(agent, "config", SACConfig())
    resolved_usd_path = Path(usd_path).resolve() if usd_path is not None else Path("")
    initial_num_envs = int(env.num_envs)
    resolved_updates_per_step = initial_num_envs if updates_per_step is None else int(updates_per_step)
    if resolved_updates_per_step <= 0:
        raise ValueError(f"updates_per_step must be positive, got {resolved_updates_per_step}")
    if update_every <= 0:
        raise ValueError(f"update_every must be positive, got {update_every}")
    print(
        f"[train] num_envs={initial_num_envs} total_env_steps={int(total_env_steps)} "
        f"updates_per_step={resolved_updates_per_step} update_density="
        f"{resolved_updates_per_step / max(initial_num_envs, 1):.3f}/sample "
        f"learning_starts={int(learning_starts)} batch_size={int(batch_size)}"
    )
    if eval_interval > 0:
        print(
            f"[train] eval_kind=training_reward eval_task={eval_task} "
            f"eval_interval={int(eval_interval)} eval_episodes={int(eval_episodes)} "
            f"eval_envs_requested={int(eval_envs)} best_metric=returns_mean "
            f"checkpoint_best_by=training_reward.returns_mean "
            f"accept_min_return={float(accept_min_return):.1f}"
        )
        print("[train] train-time eval task=both means recovery/tracking with tracking_probability=0.5.")
        print("[train] benchmark tasks are post-training checks only: circle, figure8, star, waypoint_hover")
        print("[train] IsaacLab train-time eval reuses the active env because only one SimulationContext may exist.")

    def _save_checkpoint(path: Path, *, env_steps: int, best_eval: dict[str, object] | None = None) -> None:
        save_teacher_checkpoint(
            path,
            agent=agent,
            env_step=env_steps,
            variant_id=variant_id,
            usd_path=resolved_usd_path,
            obs_dim=task_config.obs_dim,
            act_dim=task_config.act_dim,
            task_config=task_config,
            sac_config=sac_config,
            best_eval=best_eval,
        )

    def _run_eval(env_steps: int) -> dict[str, object] | None:
        nonlocal best_metrics, last_eval_step, env, obs
        if save_dir is None or usd_path is None or eval_interval <= 0:
            return None
        if last_eval_step == env_steps:
            return best_metrics
        metrics = evaluate_teacher_training_task_in_env(
            agent=agent,
            variant_id=variant_id,
            env=env,
            task_config=task_config,
            eval_task=eval_task,
            eval_episodes=eval_episodes,
            max_eval_envs=eval_envs,
            env_steps=env_steps,
            accept_min_return=accept_min_return,
            seed=seed or 0,
        )
        observations, _ = env.reset()
        obs = _select_actor_obs(observations).to(device)
        recent_episode_returns.zero_()
        recent_episode_lengths.zero_()
        append_eval_history(save_dir / "eval_history.jsonl", metrics)
        last_eval_step = env_steps
        metrics_dict = metrics.to_dict()
        if is_better_eval(metrics, best_metrics):
            best_metrics = dict(metrics_dict)
            normalized = {**best_metrics, "checkpoint_name": "best.pt", "checkpoint_path": str((save_dir / "best.pt").resolve())}
            best_metrics = normalized
            write_best_eval(save_dir / "best_eval.json", normalized)
            _save_checkpoint(save_dir / "best.pt", env_steps=env_steps, best_eval=normalized)
            print(
                f"[eval] new best step={env_steps} eval_kind={normalized['eval_kind']} "
                f"task={normalized['task']} best_by=returns_mean "
                f"eval_episode_return_mean={float(normalized['returns_mean']):.1f} "
                f"eval_episode_len_mean={float(normalized['episode_length_mean']):.0f} "
                f"terminated={float(normalized['share_terminated']):.2f} "
                f"accepted={bool(normalized['accepted'])}"
            )
        else:
            print(
                f"[eval] step={env_steps} eval_kind={metrics.eval_kind} task={metrics.task} "
                f"best_by=returns_mean eval_episode_return_mean={metrics.returns_mean:.1f} "
                f"eval_episode_len_mean={metrics.episode_length_mean:.0f} "
                f"terminated={metrics.share_terminated:.2f} accepted={metrics.accepted}"
            )
        return metrics_dict

    while env_step < total_env_steps:
        num_envs = int(env.num_envs)
        with torch.no_grad():
            action = agent.select_action(obs, deterministic=False)

        next_observations, reward, terminated, truncated, _info = env.step(action)
        next_obs = _select_actor_obs(next_observations).to(device)
        replay.add_batch(obs, action, reward, next_obs, terminated, truncated)

        rolling_return += float(reward.detach().sum().item())
        rolling_steps += num_envs
        reward_device = reward.detach().to(device=device, dtype=torch.float32).reshape(num_envs)
        done_device = (terminated | truncated).detach().to(device=device, dtype=torch.bool).reshape(num_envs)
        recent_episode_returns += reward_device
        recent_episode_lengths += 1.0
        if done_device.any():
            done_ids = done_device.nonzero(as_tuple=False).squeeze(-1)
            recent_completed_returns.extend(float(value) for value in recent_episode_returns.index_select(0, done_ids).detach().cpu().tolist())
            recent_completed_lengths.extend(float(value) for value in recent_episode_lengths.index_select(0, done_ids).detach().cpu().tolist())
            recent_episode_returns[done_ids] = 0.0
            recent_episode_lengths[done_ids] = 0.0
            del recent_completed_returns[:-20]
            del recent_completed_lengths[:-20]

        obs = next_obs
        env_step += num_envs

        if replay.size >= max(batch_size, learning_starts) and (env_step // num_envs) % update_every == 0:
            for _ in range(resolved_updates_per_step):
                batch = replay.sample(batch_size)
                agent.update(batch)
                update_step += 1

        if env_step >= next_log:
            now = time.time()
            dt = max(now - last_log_time, 1e-6)
            sps = (env_step - last_log_steps) / dt
            mean_return = rolling_return / max(rolling_steps, 1)
            return20 = sum(recent_completed_returns) / len(recent_completed_returns) if recent_completed_returns else 0.0
            len20 = sum(recent_completed_lengths) / len(recent_completed_lengths) if recent_completed_lengths else 0.0
            best_return = (
                float(best_metrics["returns_mean"])
                if best_metrics is not None and "returns_mean" in best_metrics
                else None
            )
            best_part = f"  best_eval_ret={best_return:.1f}" if best_return is not None else ""
            alpha_value = _agent_alpha_value(agent)
            print(
                f"step={env_step:>9d}  updates={update_step:>7d}  "
                f"buf={replay.size:>9d}  reward/step={mean_return:+.3f}  "
                f"return20={return20:+.1f}  episode_return20={return20:+.1f}  "
                f"len20={len20:.0f}  episode_len20={len20:.0f}  alpha={alpha_value:.3f}{best_part}  "
                f"steps/s={sps:>8.0f}  elapsed={(now - t0)/60.0:.1f}min"
            )
            next_log += log_every
            last_log_steps = env_step
            last_log_time = now
            rolling_return = 0.0
            rolling_steps = 0

        if save_dir is not None and env_step >= next_save:
            ckpt_path = save_dir / f"step_{env_step:09d}.pt"
            if keep_step_checkpoints > 0:
                _save_checkpoint(ckpt_path, env_steps=env_step, best_eval=best_metrics)
                prune_step_checkpoints(save_dir, keep=keep_step_checkpoints)
                print(f"saved checkpoint -> {ckpt_path}")
            _save_checkpoint(save_dir / "latest.pt", env_steps=env_step, best_eval=best_metrics)
            next_save += save_every

        if eval_interval > 0 and env_step >= next_eval:
            _run_eval(env_step)
            next_eval += eval_interval

    if save_dir is not None:
        _run_eval(env_step)
        _save_checkpoint(save_dir / "final.pt", env_steps=env_step, best_eval=best_metrics)
        _save_checkpoint(save_dir / "latest.pt", env_steps=env_step, best_eval=best_metrics)

    elapsed = time.time() - t0
    return {
        "env_steps": env_step,
        "updates": update_step,
        "elapsed_seconds": elapsed,
        "steps_per_second": env_step / max(elapsed, 1e-6),
        "best_metrics": best_metrics,
    }


def evaluate_teacher_benchmarks(
    *,
    agent,
    usd_path: str | Path,
    variant_id: str,
    task_config: TeacherTaskConfig,
    device: str,
    num_envs: int,
    episodes_per_task: int,
    env_steps: int,
    accept_min_score: float | None = None,
    seed: int = 0,
    tasks: tuple[str, ...] = BENCHMARK_TASK_NAMES,
    max_episode_steps: int | None = None,
) -> TeacherBenchmarkEvalMetrics:
    from isaaclab.envs import ManagerBasedRLEnv

    from uav_foundation_isaaclab.airframes.spec import AirframeSpec
    from uav_foundation_isaaclab.envs.teacher.benchmarks import resolve_named_benchmark_total_steps
    from uav_foundation_isaaclab.envs.teacher.env_cfg import build_teacher_env_cfg

    if not tasks:
        raise ValueError("At least one benchmark task is required.")
    episode_steps_by_task = {
        task_name: (
            int(max_episode_steps)
            if max_episode_steps is not None
            else resolve_named_benchmark_total_steps(task_name, task_config)
        )
        for task_name in tasks
    }
    max_task_steps = max(episode_steps_by_task.values())
    spec = AirframeSpec.from_usd(usd_path)
    env_task_cfg = replace(task_config, benchmark_task=tasks[0])
    if max_episode_steps is not None:
        env_task_cfg = replace(env_task_cfg, max_episode_steps=int(max_episode_steps))
    env_cfg = build_teacher_env_cfg(
        spec,
        num_envs=num_envs,
        device=device,
        task_config=env_task_cfg,
        episode_length_s=float(max_task_steps) * float(env_task_cfg.control_dt),
    )
    env = ManagerBasedRLEnv(cfg=env_cfg)
    command = env.command_manager.get_term("teacher_reference")
    if not hasattr(command, "set_benchmark_task"):
        env.close()
        raise RuntimeError("teacher_reference command does not support benchmark eval.")

    all_task_metrics: dict[str, object] = {}
    actor_was_training = agent.actor.training
    agent.actor.eval()
    try:
        for task_index, task_name in enumerate(tasks):
            episode_steps = episode_steps_by_task[task_name]
            print(
                f"[benchmark] start task={task_name} index={task_index + 1}/{len(tasks)} "
                f"episodes={int(episodes_per_task)} episode_steps={episode_steps} num_envs={int(num_envs)}",
                flush=True,
            )
            command.set_benchmark_task(task_name)
            task_metrics = _evaluate_single_benchmark_task(
                env=env,
                agent=agent,
                task_name=task_name,
                episodes=episodes_per_task,
                seed=seed + 100_000 + task_index * 10_000,
                max_steps=episode_steps,
                progress_label=task_name,
            )
            all_task_metrics[task_name] = task_metrics
            print(
                f"[benchmark] done task={task_name} return_mean={float(task_metrics['return_mean']):.1f} "
                f"tracking_error_mean={float(task_metrics['tracking_error_mean']):.3f} "
                f"episode_len_mean={float(task_metrics['episode_length_mean']):.0f} "
                f"terminated={float(task_metrics['share_terminated']):.2f}",
                flush=True,
            )
    finally:
        agent.actor.train(actor_was_training)
        env.close()

    return _aggregate_teacher_eval_metrics(
        variant_id=variant_id,
        env_steps=env_steps,
        tasks=tasks,
        episodes_per_task=episodes_per_task,
        accept_min_score=accept_min_score,
        task_metrics=all_task_metrics,
    )


def _resolve_eval_task_probability(eval_task: str) -> float:
    if eval_task == "recovery":
        return 0.0
    if eval_task == "tracking":
        return 1.0
    if eval_task == "both":
        return 0.5
    raise ValueError(f"eval_task must be one of recovery/tracking/both, got {eval_task!r}")


def evaluate_teacher_training_task_in_env(
    *,
    agent,
    variant_id: str,
    env,
    task_config: TeacherTaskConfig,
    eval_task: str,
    eval_episodes: int,
    env_steps: int,
    max_eval_envs: int | None = None,
    accept_min_return: float = DEFAULT_ACCEPT_MIN_RETURN,
    seed: int = 0,
) -> TeacherEvalMetrics:
    if eval_episodes <= 0:
        raise ValueError(f"eval_episodes must be positive, got {eval_episodes}")
    if max_eval_envs is not None and int(max_eval_envs) < int(env.num_envs):
        print(
            f"[eval] using existing training env with num_envs={int(env.num_envs)}; "
            f"--eval-envs={int(max_eval_envs)} is only applied by standalone eval CLI"
        )

    eval_probability = _resolve_eval_task_probability(eval_task)
    command = env.command_manager.get_term("teacher_reference") if hasattr(env, "command_manager") else None
    original_task_config = getattr(command, "task_config", None)
    original_task_name = getattr(command, "benchmark_task_name", None)
    actor_was_training = agent.actor.training
    cpu_rng_state = torch.random.get_rng_state()
    cuda_rng_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    agent.actor.eval()
    try:
        if command is not None:
            if hasattr(command, "set_benchmark_task"):
                command.set_benchmark_task(None)
            if original_task_config is not None:
                command.task_config = replace(original_task_config, tracking_probability=eval_probability)
        summary = _evaluate_single_training_task(
            env=env,
            agent=agent,
            episodes=eval_episodes,
            seed=seed + 1_000_000,
        )
    finally:
        if command is not None:
            if original_task_config is not None:
                command.task_config = original_task_config
            if hasattr(command, "set_benchmark_task"):
                command.set_benchmark_task(original_task_name)
        agent.actor.train(actor_was_training)
        torch.random.set_rng_state(cpu_rng_state)
        if cuda_rng_state is not None:
            torch.cuda.set_rng_state_all(cuda_rng_state)

    returns_mean = float(summary["returns_mean"])
    return TeacherEvalMetrics(
        variant_id=variant_id,
        env_steps=int(env_steps),
        checkpoint_name=None,
        checkpoint_path=None,
        task=eval_task,
        num_episodes=int(summary["num_episodes"]),
        returns_mean=returns_mean,
        returns_std=float(summary["returns_std"]),
        episode_length_mean=float(summary["episode_length_mean"]),
        episode_length_std=float(summary["episode_length_std"]),
        share_terminated=float(summary["share_terminated"]),
        reached_max_length_rate=float(summary["reached_max_length_rate"]),
        accepted=returns_mean >= float(accept_min_return),
        accept_min_return=float(accept_min_return),
        metric_name="returns_mean",
        metric_value=returns_mean,
    )


def _evaluate_single_training_task(*, env, agent, episodes: int, seed: int) -> dict[str, object]:
    device = agent.device
    num_envs = int(env.num_envs)
    completed_returns: list[float] = []
    completed_lengths: list[int] = []
    completed_terminated: list[float] = []
    completed_truncated: list[float] = []
    episode_index = 0
    while len(completed_returns) < episodes:
        observations, _extras = env.reset(seed=seed + episode_index)
        episode_index += 1
        obs = _select_actor_obs(observations).to(device)
        episode_return = torch.zeros(num_envs, device=device)
        episode_length = torch.zeros(num_envs, dtype=torch.long, device=device)
        alive = torch.ones(num_envs, dtype=torch.bool, device=device)
        for _step_index in range(int(env.max_episode_length)):
            with torch.no_grad():
                action = agent.select_action(obs, deterministic=True)
            observations, reward, terminated, truncated, _extras = env.step(action)
            obs = _select_actor_obs(observations).to(device)
            episode_return += reward.to(device) * alive.to(reward.dtype)
            episode_length += alive.to(episode_length.dtype)
            done = (terminated | truncated).to(device) & alive
            if done.any():
                done_ids = done.nonzero(as_tuple=False).squeeze(-1)
                for env_id in done_ids.tolist():
                    if len(completed_returns) >= episodes:
                        break
                    completed_returns.append(float(episode_return[env_id].item()))
                    completed_lengths.append(max(int(episode_length[env_id].item()), 1))
                    completed_terminated.append(float(terminated[env_id].item()))
                    completed_truncated.append(float(truncated[env_id].item()))
                alive = alive & ~done
            if len(completed_returns) >= episodes or not alive.any():
                break
    if not completed_returns:
        raise RuntimeError("teacher training-task evaluation produced no episodes")
    returns_tensor = torch.tensor(completed_returns, dtype=torch.float32)
    lengths_tensor = torch.tensor(completed_lengths, dtype=torch.float32)
    terminated_tensor = torch.tensor(completed_terminated, dtype=torch.float32)
    truncated_tensor = torch.tensor(completed_truncated, dtype=torch.float32)
    return {
        "num_episodes": len(completed_returns),
        "returns_mean": float(returns_tensor.mean().item()),
        "returns_std": float(returns_tensor.std(unbiased=False).item()),
        "episode_length_mean": float(lengths_tensor.mean().item()),
        "episode_length_std": float(lengths_tensor.std(unbiased=False).item()),
        "share_terminated": float(terminated_tensor.mean().item()),
        "reached_max_length_rate": float(truncated_tensor.mean().item()),
    }


def evaluate_teacher_benchmarks_in_env(
    *,
    agent,
    variant_id: str,
    env,
    task_config: TeacherTaskConfig,
    episodes_per_task: int,
    env_steps: int,
    max_eval_envs: int | None = None,
    accept_min_score: float | None = None,
    seed: int = 0,
    tasks: tuple[str, ...] = BENCHMARK_TASK_NAMES,
    max_episode_steps: int | None = None,
) -> TeacherBenchmarkEvalMetrics:
    from uav_foundation_isaaclab.envs.teacher.benchmarks import resolve_named_benchmark_total_steps

    if max_eval_envs is not None and int(max_eval_envs) < int(env.num_envs):
        print(
            f"[eval] using existing training env with num_envs={int(env.num_envs)}; "
            f"--eval-envs={int(max_eval_envs)} is only applied by standalone eval CLI"
        )
    command = env.command_manager.get_term("teacher_reference")
    if not hasattr(command, "set_benchmark_task"):
        raise RuntimeError("teacher_reference command does not support benchmark eval.")

    all_task_metrics: dict[str, object] = {}
    actor_was_training = agent.actor.training
    original_episode_length_s = float(env.cfg.episode_length_s)
    original_task_name = getattr(command, "benchmark_task_name", None)
    agent.actor.eval()
    try:
        for task_index, task_name in enumerate(tasks):
            command.set_benchmark_task(task_name)
            episode_steps = (
                int(max_episode_steps)
                if max_episode_steps is not None
                else resolve_named_benchmark_total_steps(task_name, task_config)
            )
            env.cfg.episode_length_s = float(episode_steps) * float(env.step_dt)
            task_metrics = _evaluate_single_benchmark_task(
                env=env,
                agent=agent,
                task_name=task_name,
                episodes=episodes_per_task,
                seed=seed + 100_000 + task_index * 10_000,
                max_steps=episode_steps,
                progress_label=task_name,
            )
            all_task_metrics[task_name] = task_metrics
    finally:
        env.cfg.episode_length_s = original_episode_length_s
        command.set_benchmark_task(original_task_name)
        agent.actor.train(actor_was_training)

    return _aggregate_teacher_eval_metrics(
        variant_id=variant_id,
        env_steps=env_steps,
        tasks=tasks,
        episodes_per_task=episodes_per_task,
        accept_min_score=accept_min_score,
        task_metrics=all_task_metrics,
    )


def _aggregate_teacher_eval_metrics(
    *,
    variant_id: str,
    env_steps: int,
    tasks: tuple[str, ...],
    episodes_per_task: int,
    accept_min_score: float | None,
    task_metrics: dict[str, object],
) -> TeacherBenchmarkEvalMetrics:
    score_values = [float(metrics["score_mean"]) for metrics in task_metrics.values()]
    return_values = [float(metrics["return_mean"]) for metrics in task_metrics.values()]
    tracking_errors = [float(metrics["tracking_error_mean"]) for metrics in task_metrics.values()]
    episode_lengths = [float(metrics["episode_length_mean"]) for metrics in task_metrics.values()]
    terminated_shares = [float(metrics["share_terminated"]) for metrics in task_metrics.values()]
    score_mean = sum(score_values) / max(len(score_values), 1)
    return_mean = sum(return_values) / max(len(return_values), 1)
    tracking_error_mean = sum(tracking_errors) / max(len(tracking_errors), 1)
    episode_length_mean = sum(episode_lengths) / max(len(episode_lengths), 1)
    share_terminated = sum(terminated_shares) / max(len(terminated_shares), 1)
    accepted = accept_min_score is not None and score_mean >= float(accept_min_score)
    return TeacherBenchmarkEvalMetrics(
        variant_id=variant_id,
        env_steps=env_steps,
        task="all" if tuple(tasks) == BENCHMARK_TASK_NAMES else ",".join(tasks),
        num_episodes=int(episodes_per_task) * len(tasks),
        score_mean=float(score_mean),
        return_mean=float(return_mean),
        tracking_error_mean=float(tracking_error_mean),
        episode_length_mean=float(episode_length_mean),
        share_terminated=float(share_terminated),
        accepted=bool(accepted),
        accept_min_score=accept_min_score,
        task_metrics=task_metrics,
    )


def _evaluate_single_benchmark_task(
    *,
    env,
    agent,
    task_name: str,
    episodes: int,
    seed: int,
    max_steps: int | None = None,
    progress_label: str | None = None,
) -> dict[str, object]:
    device = agent.device
    num_envs = int(env.num_envs)
    episode_step_limit = int(max_steps) if max_steps is not None else int(env.max_episode_length)
    command_term = env.command_manager.get_term("teacher_reference")
    benchmark_reference = getattr(command_term, "benchmark_reference", None)
    score_mask = getattr(benchmark_reference, "score_mask", None)
    if isinstance(score_mask, torch.Tensor):
        score_mask = score_mask.to(device=device, dtype=torch.bool)
    else:
        score_mask = None
    completed_returns: list[float] = []
    completed_lengths: list[int] = []
    completed_tracking_errors: list[float] = []
    completed_terminated: list[float] = []
    episode_index = 0
    while len(completed_returns) < episodes:
        observations, _extras = env.reset(seed=seed + episode_index)
        episode_index += 1
        obs = _select_actor_obs(observations).to(device)
        episode_return = torch.zeros(num_envs, device=device)
        episode_length = torch.zeros(num_envs, dtype=torch.long, device=device)
        full_tracking_error_sum = torch.zeros(num_envs, device=device)
        tracking_error_sum = torch.zeros(num_envs, device=device)
        tracking_error_count = torch.zeros(num_envs, dtype=torch.long, device=device)
        alive = torch.ones(num_envs, dtype=torch.bool, device=device)
        for step_index in range(episode_step_limit):
            with torch.no_grad():
                action = agent.select_action(obs, deterministic=True)
            observations, reward, terminated, truncated, _extras = env.step(action)
            obs = _select_actor_obs(observations).to(device)
            robot = env.scene["robot"]
            cmd = env.command_manager.get_command("teacher_reference")
            p_ref = cmd[:, 0:3]
            tracking_error = torch.linalg.norm(robot.data.root_pos_w - p_ref, dim=-1).to(device)
            episode_return += reward.to(device) * alive.to(reward.dtype)
            episode_length += alive.to(episode_length.dtype)
            full_tracking_error_sum += tracking_error * alive.to(tracking_error.dtype)
            scored = alive
            if score_mask is not None and score_mask.numel() > 0:
                scored = scored & score_mask[step_index % int(score_mask.numel())]
            tracking_error_sum += tracking_error * scored.to(tracking_error.dtype)
            tracking_error_count += scored.to(tracking_error_count.dtype)
            done = (terminated | truncated).to(device) & alive
            if done.any():
                done_ids = done.nonzero(as_tuple=False).squeeze(-1)
                for env_id in done_ids.tolist():
                    if len(completed_returns) >= episodes:
                        break
                    length = max(int(episode_length[env_id].item()), 1)
                    scored_length = int(tracking_error_count[env_id].item())
                    if scored_length > 0:
                        mean_tracking_error = tracking_error_sum[env_id] / scored_length
                    else:
                        mean_tracking_error = full_tracking_error_sum[env_id] / length
                    completed_returns.append(float(episode_return[env_id].item()))
                    completed_lengths.append(length)
                    completed_tracking_errors.append(float(mean_tracking_error.item()))
                    completed_terminated.append(float(terminated[env_id].item()))
                alive = alive & ~done
            if len(completed_returns) >= episodes or not alive.any():
                break
            if progress_label is not None and (step_index + 1) % 1000 == 0:
                print(
                    f"[benchmark] progress task={progress_label} step={step_index + 1}/{episode_step_limit} "
                    f"completed={len(completed_returns)}/{int(episodes)} alive={int(alive.sum().item())}",
                    flush=True,
                )
        if len(completed_returns) < episodes and alive.any():
            alive_ids = alive.nonzero(as_tuple=False).squeeze(-1)
            for env_id in alive_ids.tolist():
                if len(completed_returns) >= episodes:
                    break
                length = max(int(episode_length[env_id].item()), 1)
                scored_length = int(tracking_error_count[env_id].item())
                if scored_length > 0:
                    mean_tracking_error = tracking_error_sum[env_id] / scored_length
                else:
                    mean_tracking_error = full_tracking_error_sum[env_id] / length
                completed_returns.append(float(episode_return[env_id].item()))
                completed_lengths.append(length)
                completed_tracking_errors.append(float(mean_tracking_error.item()))
                completed_terminated.append(0.0)
    return_mean = sum(completed_returns) / max(len(completed_returns), 1)
    tracking_error_mean = sum(completed_tracking_errors) / max(len(completed_tracking_errors), 1)
    episode_length_mean = sum(completed_lengths) / max(len(completed_lengths), 1)
    share_terminated = sum(completed_terminated) / max(len(completed_terminated), 1)
    score_mean = return_mean - 10.0 * tracking_error_mean - 100.0 * share_terminated
    return {
        "task": task_name,
        "num_episodes": len(completed_returns),
        "score_mean": float(score_mean),
        "return_mean": float(return_mean),
        "tracking_error_mean": float(tracking_error_mean),
        "episode_length_mean": float(episode_length_mean),
        "share_terminated": float(share_terminated),
    }
