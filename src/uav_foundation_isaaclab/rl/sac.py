from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


_LOG_SQRT_TWO_PI = 0.5 * math.log(2.0 * math.pi)


@dataclass(frozen=True)
class SACConfig:
    hidden_dim: int = 256
    actor_hidden_dim: int | None = 64
    critic_hidden_dim: int | None = 256
    hidden_layers: int = 3
    lr_actor: float = 3e-4
    lr_critic: float = 3e-4
    lr_alpha: float = 1e-4
    gamma: float = 0.99
    tau: float = 0.005
    log_std_min: float = -5.0
    log_std_max: float = 2.0
    grad_clip: float = 1.0
    policy_delay: int = 2
    target_update_interval: int = 1
    target_entropy: float | None = -2.0
    initial_alpha: float = 1.0
    weight_decay: float = 0.0
    compile: str | None = None


def _build_mlp(input_dim: int, hidden_dim: int, hidden_layers: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    last_dim = input_dim
    for _ in range(max(hidden_layers, 1)):
        layers.append(nn.Linear(last_dim, hidden_dim))
        layers.append(nn.ReLU())
        last_dim = hidden_dim
    return nn.Sequential(*layers)


class Actor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int, hidden_layers: int, log_std_min: float, log_std_max: float) -> None:
        super().__init__()
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max
        self.net = _build_mlp(obs_dim, hidden_dim, hidden_layers)
        self.mean_layer = nn.Linear(hidden_dim, act_dim)
        self.log_std_layer = nn.Linear(hidden_dim, act_dim)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.net(obs)
        mean = self.mean_layer(hidden)
        log_std = self.log_std_layer(hidden).clamp(self.log_std_min, self.log_std_max)
        return mean, log_std

    def sample(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean, log_std = self(obs)
        noise = torch.randn_like(mean)
        z = mean + noise * log_std.exp()
        tanh_z = torch.tanh(z)
        log_prob = (-0.5 * noise.pow(2) - log_std - _LOG_SQRT_TWO_PI).sum(dim=-1)
        log_prob = log_prob - torch.log(1.0 - tanh_z.pow(2) + 1e-6).sum(dim=-1)
        return tanh_z, log_prob

    def deterministic_action(self, obs: torch.Tensor) -> torch.Tensor:
        mean, _ = self(obs)
        return torch.tanh(mean)


class Critic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int, hidden_layers: int) -> None:
        super().__init__()
        self.net = _build_mlp(obs_dim + act_dim, hidden_dim, hidden_layers)
        self.output = nn.Linear(hidden_dim, 1)

    def forward(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        hidden = self.net(torch.cat([obs, action], dim=-1))
        return self.output(hidden).squeeze(-1)


class SACAgent:
    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        device: torch.device,
        config: SACConfig | None = None,
    ) -> None:
        self.device = device
        self.config = config or SACConfig()
        self.act_dim = act_dim
        actor_hidden_dim = self.config.hidden_dim if self.config.actor_hidden_dim is None else self.config.actor_hidden_dim
        critic_hidden_dim = self.config.hidden_dim if self.config.critic_hidden_dim is None else self.config.critic_hidden_dim

        self.actor = Actor(
            obs_dim=obs_dim,
            act_dim=act_dim,
            hidden_dim=actor_hidden_dim,
            hidden_layers=self.config.hidden_layers,
            log_std_min=self.config.log_std_min,
            log_std_max=self.config.log_std_max,
        ).to(device)
        self.critic1 = Critic(obs_dim, act_dim, critic_hidden_dim, self.config.hidden_layers).to(device)
        self.critic2 = Critic(obs_dim, act_dim, critic_hidden_dim, self.config.hidden_layers).to(device)
        self.critic1_target = Critic(obs_dim, act_dim, critic_hidden_dim, self.config.hidden_layers).to(device)
        self.critic2_target = Critic(obs_dim, act_dim, critic_hidden_dim, self.config.hidden_layers).to(device)
        self.critic1_target.load_state_dict(self.critic1.state_dict())
        self.critic2_target.load_state_dict(self.critic2.state_dict())

        adam_kwargs: dict[str, object] = {"weight_decay": self.config.weight_decay}
        if device.type == "cuda":
            adam_kwargs["fused"] = True
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(),
            lr=self.config.lr_actor,
            **adam_kwargs,
        )
        self.critic1_optimizer = torch.optim.Adam(
            self.critic1.parameters(),
            lr=self.config.lr_critic,
            **adam_kwargs,
        )
        self.critic2_optimizer = torch.optim.Adam(
            self.critic2.parameters(),
            lr=self.config.lr_critic,
            **adam_kwargs,
        )
        self._critic1_params = list(self.critic1.parameters())
        self._critic2_params = list(self.critic2.parameters())
        self._critic1_target_params = list(self.critic1_target.parameters())
        self._critic2_target_params = list(self.critic2_target.parameters())

        target_entropy = self.config.target_entropy
        if target_entropy is None:
            target_entropy = -float(act_dim)
        self.target_entropy = float(target_entropy)
        initial_alpha = max(float(self.config.initial_alpha), 1e-6)
        self.log_alpha = torch.tensor(math.log(initial_alpha), device=device, requires_grad=True)
        alpha_adam_kwargs: dict[str, object] = {}
        if device.type == "cuda":
            alpha_adam_kwargs["fused"] = True
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=self.config.lr_alpha, **alpha_adam_kwargs)
        self._n_updates = 0

        self._actor_forward = self.actor.forward
        self._critic1_forward = self.critic1.forward
        self._critic2_forward = self.critic2.forward
        self._critic1_target_forward = self.critic1_target.forward
        self._critic2_target_forward = self.critic2_target.forward
        self._compile_mode: str | None = None
        if self.config.compile is not None and device.type == "cuda":
            self._compile_mode = self._try_install_compiled_forwards(self.config.compile)

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

    def _try_install_compiled_forwards(self, mode: str) -> str | None:
        if not hasattr(torch, "compile"):
            return None
        try:
            self._actor_forward = torch.compile(self.actor, mode=mode, dynamic=False)
            self._critic1_forward = torch.compile(self.critic1, mode=mode, dynamic=False)
            self._critic2_forward = torch.compile(self.critic2, mode=mode, dynamic=False)
            self._critic1_target_forward = torch.compile(self.critic1_target, mode=mode, dynamic=False)
            self._critic2_target_forward = torch.compile(self.critic2_target, mode=mode, dynamic=False)
            return mode
        except Exception as exc:
            import warnings

            warnings.warn(f"torch.compile failed ({exc!r}); falling back to eager", RuntimeWarning, stacklevel=2)
            self._actor_forward = self.actor.forward
            self._critic1_forward = self.critic1.forward
            self._critic2_forward = self.critic2.forward
            self._critic1_target_forward = self.critic1_target.forward
            self._critic2_target_forward = self.critic2_target.forward
            return None

    def _actor_sample(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean, log_std = self._actor_forward(obs)
        noise = torch.randn_like(mean)
        z = mean + noise * log_std.exp()
        tanh_z = torch.tanh(z)
        log_prob = (-0.5 * noise.pow(2) - log_std - _LOG_SQRT_TWO_PI).sum(dim=-1)
        log_prob = log_prob - torch.log(1.0 - tanh_z.pow(2) + 1e-6).sum(dim=-1)
        return tanh_z, log_prob

    @torch.no_grad()
    def select_action(self, obs: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        if deterministic:
            return self.actor.deterministic_action(obs)
        action, _ = self._actor_sample(obs)
        return action

    def update(
        self,
        batch: dict[str, torch.Tensor],
        actor_batch: dict[str, torch.Tensor] | None = None,
        *,
        allow_actor_update: bool = True,
    ) -> dict[str, float | bool]:
        obs = batch["obs"]
        action = batch["action"]
        reward = batch["reward"]
        next_obs = batch["next_obs"]
        terminated = batch["terminated"]

        with torch.no_grad():
            next_action, next_log_pi = self._actor_sample(next_obs)
            q1_target = self._critic1_target_forward(next_obs, next_action)
            q2_target = self._critic2_target_forward(next_obs, next_action)
            q_target = torch.min(q1_target, q2_target) - self.alpha * next_log_pi
            target_q = reward + self.config.gamma * (1.0 - terminated) * q_target

        q1 = self._critic1_forward(obs, action)
        q2 = self._critic2_forward(obs, action)
        critic1_loss = F.mse_loss(q1, target_q)
        critic2_loss = F.mse_loss(q2, target_q)

        self.critic1_optimizer.zero_grad(set_to_none=True)
        self.critic2_optimizer.zero_grad(set_to_none=True)
        (critic1_loss + critic2_loss).backward()
        nn.utils.clip_grad_norm_(self._critic1_params, self.config.grad_clip)
        nn.utils.clip_grad_norm_(self._critic2_params, self.config.grad_clip)
        self.critic1_optimizer.step()
        self.critic2_optimizer.step()

        self._n_updates += 1
        target_updated = (self._n_updates % max(self.config.target_update_interval, 1)) == 0
        if target_updated:
            tau = self.config.tau
            one_minus_tau = 1.0 - tau
            with torch.no_grad():
                source1 = [p.data for p in self._critic1_params]
                target1 = [p.data for p in self._critic1_target_params]
                torch._foreach_mul_(target1, one_minus_tau)
                torch._foreach_add_(target1, source1, alpha=tau)
                source2 = [p.data for p in self._critic2_params]
                target2 = [p.data for p in self._critic2_target_params]
                torch._foreach_mul_(target2, one_minus_tau)
                torch._foreach_add_(target2, source2, alpha=tau)

        actor_updated = allow_actor_update and (self._n_updates % max(self.config.policy_delay, 1)) == 0
        actor_loss_value = float("nan")
        alpha_loss_value = float("nan")

        if actor_updated:
            actor_obs = obs if actor_batch is None else actor_batch["obs"]
            new_action, log_pi = self._actor_sample(actor_obs)
            q1_pi = self._critic1_forward(actor_obs, new_action)
            q2_pi = self._critic2_forward(actor_obs, new_action)
            q_pi = torch.min(q1_pi, q2_pi)
            actor_loss = (self.alpha.detach() * log_pi - q_pi).mean()

            self.actor_optimizer.zero_grad(set_to_none=True)
            actor_loss.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.config.grad_clip)
            self.actor_optimizer.step()

            alpha_loss = -(self.log_alpha * (log_pi.detach() + self.target_entropy)).mean()
            self.alpha_optimizer.zero_grad(set_to_none=True)
            alpha_loss.backward()
            self.alpha_optimizer.step()
            self.log_alpha.data.clamp_(min=-12.0, max=6.0)

            actor_loss_value = float(actor_loss.item())
            alpha_loss_value = float(alpha_loss.item())

        return {
            "critic1_loss": float(critic1_loss.item()),
            "critic2_loss": float(critic2_loss.item()),
            "actor_loss": actor_loss_value,
            "alpha_loss": alpha_loss_value,
            "alpha": float(self.alpha.item()),
            "actor_updated": actor_updated,
            "target_updated": target_updated,
        }
