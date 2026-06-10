"""Distillation rollout — collects teacher-aligned episodes into ``EpochDataset``.

Major change vs mjlab port: this version supports any ``num_envs >= 1``. The
mjlab implementation hard-coded ``num_envs == 1`` because mjlab+warp could not
scale single-airframe envs cheaply on a single process. With Isaac Lab's
PhysX-GPU backend ``num_envs`` of 64 to 1024 is normal, and the savings are
proportional (the mjlab student took 11 days largely because of this).
"""
from __future__ import annotations

from collections.abc import Callable

import torch

from .dataset import EpochDataset
from .observations import student_obs_from_env, teacher_obs_from_observations


StudentObsFn = Callable[[object, torch.Tensor], torch.Tensor]


def collect_teacher_episodes(
    *,
    base_env,
    entry,
    student,
    dataset: EpochDataset,
    episodes: int,
    teacher_forcing: bool,
    seed: int | None,
    student_obs_fn: StudentObsFn = student_obs_from_env,
) -> dict[str, float | int]:
    """Collect teacher-aligned episodes into ``dataset``.

    Lanes proceed independently. A completed episode (terminated or truncated)
    is flushed to ``dataset`` as a single contiguous block — ``EpochDataset``'s
    BPTT iterator depends on contiguous episode layout.
    """
    if episodes <= 0:
        raise ValueError(f"episodes must be positive, got {episodes}")
    observations, _extras = base_env.reset(seed=seed)
    num_envs = int(base_env.num_envs)
    if num_envs <= 0:
        raise ValueError(f"base_env.num_envs must be positive, got {num_envs}")
    device = torch.device(str(base_env.device))
    hidden = student.init_hidden(batch_size=num_envs, device=device)

    lane_obs: list[list[torch.Tensor]] = [[] for _ in range(num_envs)]
    lane_actions: list[list[torch.Tensor]] = [[] for _ in range(num_envs)]
    lane_dones: list[list[bool]] = [[] for _ in range(num_envs)]

    completed_episodes = 0
    total_reward = 0.0
    total_steps = 0
    teacher_id = str(entry.variant_id)

    while completed_episodes < episodes:
        teacher_obs = teacher_obs_from_observations(observations).to(device)
        offset = entry.steady_state_position_offset
        if offset is None:
            offset = torch.zeros(3, dtype=torch.float32, device=device)
        student_obs = student_obs_fn(base_env, offset).to(device)
        with torch.no_grad():
            teacher_action = entry.teacher_agent.select_action(teacher_obs, deterministic=True)
            student_action, hidden = student.forward_step(student_obs, hidden)
            control_action = teacher_action if teacher_forcing else student_action.detach()

        next_observations, reward, terminated, truncated, _extras = base_env.step(control_action)
        done = terminated | truncated
        total_reward += float(reward.detach().sum().item())
        total_steps += num_envs

        student_obs_cpu = student_obs.detach().to("cpu")
        teacher_action_cpu = teacher_action.detach().to("cpu")
        done_cpu = done.detach().to("cpu")
        for lane in range(num_envs):
            lane_obs[lane].append(student_obs_cpu[lane])
            lane_actions[lane].append(teacher_action_cpu[lane])
            lane_dones[lane].append(bool(done_cpu[lane].item()))

        observations = next_observations

        if done.any():
            done_ids = done.nonzero(as_tuple=False).squeeze(-1).tolist()
            for lane in done_ids:
                if completed_episodes >= episodes:
                    break
                dataset.start_episode(teacher_id=teacher_id)
                lane_length = len(lane_obs[lane])
                for step_index in range(lane_length):
                    is_last = step_index == lane_length - 1
                    dataset.add_sample(
                        lane_obs[lane][step_index],
                        lane_actions[lane][step_index],
                        done=lane_dones[lane][step_index] if is_last else False,
                    )
                lane_obs[lane].clear()
                lane_actions[lane].clear()
                lane_dones[lane].clear()
                completed_episodes += 1
            keep = (~done).to(dtype=hidden.dtype, device=hidden.device).unsqueeze(-1)
            hidden = hidden * keep

    return {
        "episodes": completed_episodes,
        "steps": total_steps,
        "return_mean": total_reward / max(completed_episodes * max(num_envs, 1), 1),
    }
