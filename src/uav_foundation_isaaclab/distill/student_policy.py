from __future__ import annotations

import torch
import torch.nn as nn


class StudentPolicy(nn.Module):
    def __init__(self, obs_dim: int = 22, act_dim: int = 4, hidden_dim: int = 16) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.hidden_dim = int(hidden_dim)
        self.encoder = nn.Sequential(
            nn.Linear(self.obs_dim, self.hidden_dim),
            nn.ReLU(),
        )
        self.gru = nn.GRUCell(self.hidden_dim, self.hidden_dim)
        self.head = nn.Linear(self.hidden_dim, self.act_dim)

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(batch_size, self.hidden_dim, dtype=torch.float32, device=device)

    def forward_step(self, obs: torch.Tensor, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = self.encoder(obs)
        next_hidden = self.gru(encoded, hidden)
        action = torch.tanh(self.head(next_hidden))
        return action, next_hidden

    def forward_sequence(
        self,
        obs: torch.Tensor,
        reset: torch.Tensor,
        hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if obs.ndim != 3:
            raise ValueError(f"obs must have shape [time, batch, obs_dim], got {tuple(obs.shape)}")
        time_steps, batch_size, _obs_dim = obs.shape
        reset_mask = reset
        if reset_mask.ndim == 3:
            reset_mask = reset_mask.squeeze(-1)
        if reset_mask.shape != (time_steps, batch_size):
            raise ValueError("reset must have shape [time, batch] or [time, batch, 1]")
        reset_mask = reset_mask.to(dtype=torch.bool, device=obs.device)
        if hidden is None:
            hidden = self.init_hidden(batch_size=batch_size, device=obs.device)

        actions: list[torch.Tensor] = []
        for step_index in range(time_steps):
            if reset_mask[step_index].any():
                keep = (~reset_mask[step_index]).to(dtype=hidden.dtype).unsqueeze(-1)
                hidden = hidden * keep
            action, hidden = self.forward_step(obs[step_index], hidden)
            actions.append(action)
        return torch.stack(actions, dim=0), hidden
