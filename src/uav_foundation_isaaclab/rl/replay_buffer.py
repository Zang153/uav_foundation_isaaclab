from __future__ import annotations

import torch


class ReplayBuffer:
    """Fixed-size replay buffer stored entirely on one torch device."""

    def __init__(self, capacity: int, obs_dim: int, act_dim: int, device: torch.device) -> None:
        self.capacity = capacity
        self.device = device
        self._ptr = 0
        self._size = 0
        self._obs = torch.zeros(capacity, obs_dim, device=device, dtype=torch.float32)
        self._act = torch.zeros(capacity, act_dim, device=device, dtype=torch.float32)
        self._rew = torch.zeros(capacity, device=device, dtype=torch.float32)
        self._next_obs = torch.zeros(capacity, obs_dim, device=device, dtype=torch.float32)
        self._terminated = torch.zeros(capacity, device=device, dtype=torch.float32)
        self._truncated = torch.zeros(capacity, device=device, dtype=torch.float32)

    def add_batch(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
        reward: torch.Tensor,
        next_obs: torch.Tensor,
        terminated: torch.Tensor,
        truncated: torch.Tensor,
    ) -> None:
        batch_size = obs.shape[0]
        capacity = self.capacity
        ptr = self._ptr
        end = ptr + batch_size
        if end <= capacity:
            sl = slice(ptr, end)
            self._obs[sl].copy_(obs.detach())
            self._act[sl].copy_(action.detach())
            self._rew[sl].copy_(reward.detach())
            self._next_obs[sl].copy_(next_obs.detach())
            self._terminated[sl].copy_(terminated.detach().to(torch.float32))
            self._truncated[sl].copy_(truncated.detach().to(torch.float32))
        else:
            indices = torch.arange(ptr, end, device=self.device) % capacity
            self._obs[indices] = obs.detach()
            self._act[indices] = action.detach()
            self._rew[indices] = reward.detach()
            self._next_obs[indices] = next_obs.detach()
            self._terminated[indices] = terminated.detach().to(torch.float32)
            self._truncated[indices] = truncated.detach().to(torch.float32)
        self._ptr = end % capacity
        self._size = min(self._size + batch_size, capacity)

    def sample(self, batch_size: int) -> dict[str, torch.Tensor]:
        indices = torch.randint(0, self._size, (batch_size,), device=self.device)
        return {
            "obs": self._obs[indices],
            "action": self._act[indices],
            "reward": self._rew[indices],
            "next_obs": self._next_obs[indices],
            "terminated": self._terminated[indices],
            "truncated": self._truncated[indices],
            "done": torch.maximum(self._terminated[indices], self._truncated[indices]),
        }

    @property
    def size(self) -> int:
        return self._size

    def __len__(self) -> int:
        return self._size
