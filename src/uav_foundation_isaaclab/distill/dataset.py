from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Iterator

import torch


@dataclass(frozen=True)
class BpttBatch:
    student_obs: torch.Tensor
    teacher_action: torch.Tensor
    reset: torch.Tensor
    valid: torch.Tensor | None = None


class EpochDataset:
    def __init__(self, *, obs_dim: int = 22, act_dim: int = 4) -> None:
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self._student_obs: list[torch.Tensor] = []
        self._teacher_action: list[torch.Tensor] = []
        self._done: list[bool] = []
        self.episode_start_idx: list[int] = []
        self.teacher_ids: list[str] = []

    @property
    def num_samples(self) -> int:
        return len(self._student_obs)

    @property
    def num_episodes(self) -> int:
        return len(self.episode_start_idx)

    def start_episode(self, *, teacher_id: str) -> None:
        self.episode_start_idx.append(self.num_samples)
        self.teacher_ids.append(str(teacher_id))

    def add_sample(self, student_obs: torch.Tensor, teacher_action: torch.Tensor, *, done: bool) -> None:
        obs = student_obs.detach().to(dtype=torch.float32, device="cpu").reshape(-1)
        action = teacher_action.detach().to(dtype=torch.float32, device="cpu").reshape(-1)
        if obs.numel() != self.obs_dim:
            raise ValueError(f"student_obs has {obs.numel()} values, expected {self.obs_dim}")
        if action.numel() != self.act_dim:
            raise ValueError(f"teacher_action has {action.numel()} values, expected {self.act_dim}")
        self._student_obs.append(obs)
        self._teacher_action.append(action)
        self._done.append(bool(done))

    def tensors(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not self._student_obs:
            raise ValueError("dataset is empty")
        return (
            torch.stack(self._student_obs, dim=0),
            torch.stack(self._teacher_action, dim=0),
            torch.tensor(self._done, dtype=torch.bool),
        )

    def _episode_end_indices(self) -> list[int]:
        ends: list[int] = []
        for start_idx in self.episode_start_idx:
            end_idx = start_idx
            while end_idx < self.num_samples:
                if self._done[end_idx]:
                    ends.append(end_idx + 1)
                    break
                end_idx += 1
            else:
                ends.append(self.num_samples)
        return ends

    def iter_bptt_batches(
        self,
        *,
        bptt_len: int,
        batch_size: int,
        seed: int,
    ) -> Iterator[BpttBatch]:
        if bptt_len <= 0:
            raise ValueError(f"bptt_len must be positive, got {bptt_len}")
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        student_obs, teacher_action, _done = self.tensors()
        episode_order = list(range(self.num_episodes))
        random.Random(seed).shuffle(episode_order)
        end_indices = self._episode_end_indices()

        sequences: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for episode_position, episode_index in enumerate(episode_order):
            start = self.episode_start_idx[episode_index]
            end = end_indices[episode_index]
            obs_seq = student_obs[start:end]
            action_seq = teacher_action[start:end]
            reset_seq = torch.zeros(len(obs_seq), dtype=torch.bool)
            if episode_position > 0 and len(reset_seq) > 0:
                reset_seq[0] = True
            sequences.append((obs_seq, action_seq, reset_seq))

        cursor = 0
        while cursor < len(sequences):
            batch_obs = torch.zeros(bptt_len, batch_size, self.obs_dim, dtype=torch.float32)
            batch_action = torch.zeros(bptt_len, batch_size, self.act_dim, dtype=torch.float32)
            batch_reset = torch.zeros(bptt_len, batch_size, dtype=torch.bool)
            batch_valid = torch.zeros(bptt_len, batch_size, dtype=torch.bool)

            for lane in range(batch_size):
                time_index = 0
                while time_index < bptt_len and cursor < len(sequences):
                    obs_seq, action_seq, reset_seq = sequences[cursor]
                    take = min(bptt_len - time_index, len(obs_seq))
                    batch_obs[time_index : time_index + take, lane] = obs_seq[:take]
                    batch_action[time_index : time_index + take, lane] = action_seq[:take]
                    batch_reset[time_index : time_index + take, lane] = reset_seq[:take]
                    batch_valid[time_index : time_index + take, lane] = True
                    time_index += take
                    if take == len(obs_seq):
                        cursor += 1
                    else:
                        sequences[cursor] = (obs_seq[take:], action_seq[take:], reset_seq[take:])
                        break

            if batch_valid.any():
                yield BpttBatch(
                    student_obs=batch_obs,
                    teacher_action=batch_action,
                    reset=batch_reset,
                    valid=batch_valid,
                )
