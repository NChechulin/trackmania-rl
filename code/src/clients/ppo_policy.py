from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from feature import FeatureVector
from state import InputState


@dataclass
class PPOConfig:
    lr: float = 3e-4
    gamma: float = 0.997
    gae_lambda: float = 0.97
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.02
    max_grad_norm: float = 0.5
    ppo_epochs: int = 4


class PPOActorCritic(nn.Module):
    def __init__(self, obs_dim: int, hidden_dim: int = 192, action_dim: int = 2):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.actor_head = nn.Linear(hidden_dim, action_dim)
        self.critic_head = nn.Linear(hidden_dim, 1)
        self.log_std = nn.Parameter(torch.zeros(action_dim))

    def _features(self, obs: torch.Tensor) -> torch.Tensor:
        return self.backbone(obs)

    def policy_mean(self, obs: torch.Tensor) -> torch.Tensor:
        # Output in [-1, 1] so it maps directly to steer/gas range.
        return torch.tanh(self.actor_head(self._features(obs)))

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic_head(self._features(obs)).squeeze(-1)

    def dist(self, obs: torch.Tensor) -> Normal:
        mean = self.policy_mean(obs)
        std = self.log_std.exp().expand_as(mean)
        return Normal(mean, std)

    def act(
        self, obs: torch.Tensor, deterministic: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dist = self.dist(obs)
        action = dist.mean if deterministic else dist.rsample()
        action = torch.clamp(action, -1.0, 1.0)
        log_prob = dist.log_prob(action).sum(dim=-1)
        value = self.value(obs)
        return action, log_prob, value

    def evaluate_actions(
        self, obs: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dist = self.dist(obs)
        log_prob = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.value(obs)
        return log_prob, entropy, value


class PPOAgent:
    def __init__(self, obs_dim: int, config: PPOConfig | None = None):
        self.config = config or PPOConfig()
        self.model = PPOActorCritic(obs_dim=obs_dim)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.config.lr)

    @staticmethod
    def _ensure_batch(obs: torch.Tensor) -> torch.Tensor:
        if obs.dim() == 1:
            return obs.unsqueeze(0)
        return obs

    def feature_to_input_state(
        self, feature: FeatureVector, deterministic: bool = True
    ) -> InputState:
        input_state, _, _, _, _ = self.act_from_feature(
            feature,
            deterministic=deterministic,
            with_grad=False,
        )
        return input_state

    def act_from_feature(
        self,
        feature: FeatureVector,
        deterministic: bool = False,
        with_grad: bool = False,
    ) -> tuple[InputState, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        obs = feature.to_flat_torch().float()
        batched_obs = self._ensure_batch(obs)

        if with_grad:
            action, log_prob, value = self.model.act(
                batched_obs,
                deterministic=deterministic,
            )
        else:
            with torch.no_grad():
                action, log_prob, value = self.model.act(
                    batched_obs,
                    deterministic=deterministic,
                )

        action_np = action.squeeze(0).detach().cpu().numpy()
        steer = float(np.clip(action_np[0], -1.0, 1.0))
        gas = float(np.clip(action_np[1], -1.0, 1.0))
        input_state = InputState(steer=steer, gas=gas)

        return (
            input_state,
            obs.detach().clone(),
            action.squeeze(0).detach().clone(),
            log_prob.squeeze(0).detach().clone(),
            value.squeeze(0).detach().clone(),
        )

    def ppo_update(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        old_log_probs: torch.Tensor,
        returns: torch.Tensor,
        advantages: torch.Tensor,
    ) -> dict:
        obs = self._ensure_batch(obs).float()
        actions = self._ensure_batch(actions).float()
        old_log_probs = old_log_probs.float().view(-1)
        returns = returns.float().view(-1)
        advantages = advantages.float().view(-1)

        adv_mean = advantages.mean()
        adv_std = advantages.std(unbiased=False) + 1e-8
        advantages = (advantages - adv_mean) / adv_std

        metrics = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "loss": 0.0}

        for _ in range(self.config.ppo_epochs):
            new_log_probs, entropy, values = self.model.evaluate_actions(obs, actions)
            ratio = torch.exp(new_log_probs - old_log_probs)
            surr1 = ratio * advantages
            surr2 = (
                torch.clamp(
                    ratio,
                    1.0 - self.config.clip_eps,
                    1.0 + self.config.clip_eps,
                )
                * advantages
            )
            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss = 0.5 * (returns - values).pow(2).mean()
            entropy_bonus = entropy.mean()

            loss = (
                policy_loss
                + self.config.vf_coef * value_loss
                - self.config.ent_coef * entropy_bonus
            )

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
            self.optimizer.step()

            metrics["policy_loss"] = float(policy_loss.detach().cpu().item())
            metrics["value_loss"] = float(value_loss.detach().cpu().item())
            metrics["entropy"] = float(entropy_bonus.detach().cpu().item())
            metrics["loss"] = float(loss.detach().cpu().item())

        return metrics

    def save(self, path: str) -> None:
        torch.save({"model": self.model.state_dict()}, path)

    def load(self, path: str) -> None:
        payload = torch.load(path, map_location="cpu")
        self.model.load_state_dict(payload["model"])
