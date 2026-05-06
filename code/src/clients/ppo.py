from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import time as systime

import numpy as np
import torch
import torch.nn as nn
from tminterface.interface import TMInterface

from clients.feature import FeatureExtractionClient
from clients.reward import TrackRewardCalculator
from feature import FeatureVector
from state import InputState

_VECTOR_FIELDS = {
    "velocity_local",
    "position_delta_local",
    "to_centerline_local",
    "track_direction_local",
    "future_direction_5m_local",
    "future_direction_15m_local",
    "future_direction_30m_local",
}


def _feature_dim() -> int:
    from dataclasses import fields

    return sum(
        3 if field.name in _VECTOR_FIELDS else 1 for field in fields(FeatureVector)
    )


def _layer_init(
    layer: nn.Linear, std: float = np.sqrt(2), bias_const: float = 0.0
) -> nn.Linear:
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int = 2):
        super().__init__()
        self.backbone = nn.Sequential(
            _layer_init(nn.Linear(obs_dim, 256)),
            nn.Tanh(),
            _layer_init(nn.Linear(256, 256)),
            nn.Tanh(),
        )
        self.actor_mean = _layer_init(nn.Linear(256, action_dim), std=0.01)
        self.critic = _layer_init(nn.Linear(256, 1), std=1.0)
        self.actor_log_std = nn.Parameter(torch.zeros(action_dim))

    def get_dist_and_value(self, obs: torch.Tensor):
        features = self.backbone(obs)
        mean = torch.tanh(self.actor_mean(features))
        std = self.actor_log_std.exp().expand_as(mean)
        value = self.critic(features).squeeze(-1)
        return mean, std, value

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        action: torch.Tensor | None = None,
        deterministic: bool = False,
    ):
        mean, std, value = self.get_dist_and_value(obs)
        dist = torch.distributions.Normal(mean, std)

        if action is None:
            raw_action = mean if deterministic else dist.rsample()
            action = torch.tanh(raw_action)
        else:
            action = action.clamp(-0.999999, 0.999999)
            raw_action = torch.atanh(action)

        log_prob = dist.log_prob(raw_action).sum(-1)
        log_prob -= torch.log(1 - action.pow(2) + 1e-6).sum(-1)
        entropy = dist.entropy().sum(-1)
        return action, log_prob, entropy, value

    def get_value(self, obs: torch.Tensor):
        _, _, value = self.get_dist_and_value(obs)
        return value


@dataclass
class RolloutBatch:
    observations: list[np.ndarray] = field(default_factory=list)
    actions: list[np.ndarray] = field(default_factory=list)
    log_probs: list[float] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)
    dones: list[bool] = field(default_factory=list)
    values: list[float] = field(default_factory=list)

    def clear(self) -> None:
        self.observations.clear()
        self.actions.clear()
        self.log_probs.clear()
        self.rewards.clear()
        self.dones.clear()
        self.values.clear()

    def __len__(self) -> int:
        return len(self.rewards)


class PPOClient(FeatureExtractionClient):
    def __init__(
        self,
        centerline_path: Path,
        track_path: Path,
        simulation_speed: float = 1.0,
        deterministic: bool = False,
        weights_path: Path | None = None,
        device: str | None = None,
        max_episode_time_ms: int = 45_000,
    ) -> None:
        super().__init__(
            centerline_path=centerline_path,
            track_path=track_path,
            simulation_speed=simulation_speed,
        )
        self.deterministic = deterministic
        self.weights_path = Path(weights_path) if weights_path is not None else None
        self.device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.max_episode_time_ms = max_episode_time_ms

        self.gamma = 0.995
        self.gae_lambda = 0.97

        self.clip_coef = 0.3  # was too tight
        self.entropy_coef = 0.01  # 🔥 MASSIVE FIX (was 0.092!!)
        self.value_coef = 0.5

        self.max_grad_norm = 0.5

        self.rollout_size = 4096  # more stable gradients
        self.update_epochs = 10  # more learning per batch
        self.minibatch_size = 256  # better gradient signal

        self.learning_rate = 3e-4  # was too low for PPO
        self.print_every_updates = 1

        self.reward_calculator = TrackRewardCalculator()
        self.rollout = RolloutBatch()
        self.model = ActorCritic(_feature_dim()).to(self.device)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=self.learning_rate, eps=1e-5
        )

        self._pending_obs: np.ndarray | None = None
        self._pending_action: np.ndarray | None = None
        self._pending_log_prob: float | None = None
        self._pending_value: float | None = None
        self._pending_feat: Any | None = None
        self._update_count = 0
        self._episode_return = 0.0
        self._episode_start_time: float | None = None
        self._episode_length = 0
        self._script_start_time = systime.time()
        self._total_game_time = 0

        if self.weights_path is not None and self.weights_path.exists():
            self._load_weights(self.weights_path)

    def on_registered(self, iface: TMInterface) -> None:
        super().on_registered(iface)
        self.reward_calculator.reset()
        self._pending_obs = None
        self._pending_action = None
        self._pending_log_prob = None
        self._pending_value = None
        self._pending_feat = None
        self._episode_return = 0.0
        self._episode_length = 0
        self._episode_start_time = systime.time()

    def on_deregistered(self, iface):
        if self.weights_path is not None:
            self._save_weights(self.weights_path)
        super().on_deregistered(iface)

    def _feature_to_obs(self, feat: FeatureVector) -> np.ndarray:
        return feat.to_flat_numpy(dtype=np.float32)

    def _obs_to_tensor(self, obs: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(obs).to(self.device).unsqueeze(0)

    def _sample_action(self, obs: np.ndarray) -> tuple[np.ndarray, float, float]:
        obs_tensor = self._obs_to_tensor(obs)
        with torch.no_grad():
            action_tensor, log_prob_tensor, _, value_tensor = (
                self.model.get_action_and_value(
                    obs_tensor,
                    deterministic=self.deterministic,
                )
            )
        action = action_tensor.squeeze(0).cpu().numpy().astype(np.float32)
        log_prob = float(log_prob_tensor.item())
        value = float(value_tensor.item())
        return action, log_prob, value

    def _append_transition(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        log_prob: float,
        reward: float,
        done: bool,
        value: float,
    ) -> None:
        self.rollout.observations.append(obs)
        self.rollout.actions.append(action)
        self.rollout.log_probs.append(log_prob)
        self.rollout.rewards.append(reward)
        self.rollout.dones.append(done)
        self.rollout.values.append(value)

    def _maybe_train(self, force: bool = False) -> None:
        if not force and len(self.rollout) < self.rollout_size:
            return
        if force and len(self.rollout) < 8:
            return

        obs = torch.as_tensor(
            np.asarray(self.rollout.observations),
            dtype=torch.float32,
            device=self.device,
        )
        actions = torch.as_tensor(
            np.asarray(self.rollout.actions), dtype=torch.float32, device=self.device
        )
        old_log_probs = torch.as_tensor(
            np.asarray(self.rollout.log_probs), dtype=torch.float32, device=self.device
        )
        rewards = torch.as_tensor(
            np.asarray(self.rollout.rewards), dtype=torch.float32, device=self.device
        )
        dones = torch.as_tensor(
            np.asarray(self.rollout.dones), dtype=torch.float32, device=self.device
        )
        values = torch.as_tensor(
            np.asarray(self.rollout.values), dtype=torch.float32, device=self.device
        )

        with torch.no_grad():
            last_value = torch.tensor(0.0, device=self.device)
            if self._pending_obs is not None and not bool(self.finished):
                last_value = self.model.get_value(
                    self._obs_to_tensor(self._pending_obs)
                ).squeeze(0)

            advantages = torch.zeros_like(rewards)
            last_gae = 0.0
            for step in reversed(range(len(rewards))):
                next_non_terminal = 1.0 - dones[step]
                next_value = (
                    last_value if step == len(rewards) - 1 else values[step + 1]
                )
                delta = (
                    rewards[step]
                    + self.gamma * next_value * next_non_terminal
                    - values[step]
                )
                last_gae = (
                    delta + self.gamma * self.gae_lambda * next_non_terminal * last_gae
                )
                advantages[step] = last_gae
            returns = advantages + values

        batch_size = len(rewards)
        indices = torch.randperm(batch_size, device=self.device)
        policy_losses = []
        value_losses = []
        entropy_losses = []
        approx_kls = []
        clip_fracs = []

        for _ in range(self.update_epochs):
            for start in range(0, batch_size, self.minibatch_size):
                end = start + self.minibatch_size
                mb_inds = indices[start:end]

                _, new_log_prob, entropy, new_value = self.model.get_action_and_value(
                    obs[mb_inds],
                    actions[mb_inds],
                    deterministic=False,
                )

                log_ratio = new_log_prob - old_log_probs[mb_inds]
                ratio = log_ratio.exp()
                mb_advantages = advantages[mb_inds]
                mb_advantages = (mb_advantages - mb_advantages.mean()) / (
                    mb_advantages.std(unbiased=False) + 1e-8
                )

                pg_loss_1 = -mb_advantages * ratio
                pg_loss_2 = -mb_advantages * torch.clamp(
                    ratio, 1 - self.clip_coef, 1 + self.clip_coef
                )
                policy_loss = torch.max(pg_loss_1, pg_loss_2).mean()

                new_value = new_value.view(-1)
                value_loss = 0.5 * (returns[mb_inds] - new_value).pow(2).mean()
                entropy_loss = entropy.mean()

                loss = (
                    policy_loss
                    - self.entropy_coef * entropy_loss
                    + self.value_coef * value_loss
                )

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.optimizer.step()

                approx_kl = (old_log_probs[mb_inds] - new_log_prob).mean().abs().item()
                clip_frac = ((ratio - 1.0).abs() > self.clip_coef).float().mean().item()

                policy_losses.append(float(policy_loss.item()))
                value_losses.append(float(value_loss.item()))
                entropy_losses.append(float(entropy_loss.item()))
                approx_kls.append(float(approx_kl))
                clip_fracs.append(float(clip_frac))

        explained_variance = self._explained_variance(returns, values)
        self._update_count += 1

        if self.weights_path is not None:
            self._save_weights(self.weights_path)

        if self._update_count % self.print_every_updates == 0:
            print(
                "PPO update "
                f"{self._update_count}: "
                f"loss_pi={np.mean(policy_losses):.4f}, "
                f"loss_v={np.mean(value_losses):.4f}, "
                f"entropy={np.mean(entropy_losses):.4f}, "
                f"kl={np.mean(approx_kls):.4f}, "
                f"clipfrac={np.mean(clip_fracs):.4f}, "
                f"explained_var={explained_variance:.4f}, "
                f"episode_return={self._episode_return:.2f}, "
                f"episode_length={self._episode_length}"
            )

        self.rollout.clear()

    @staticmethod
    def _explained_variance(returns: torch.Tensor, values: torch.Tensor) -> float:
        variance_returns = torch.var(returns, unbiased=False)
        if variance_returns.item() == 0.0:
            return 0.0
        return float(
            1.0 - torch.var(returns - values, unbiased=False) / variance_returns
        )

    def _save_weights(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "update_count": self._update_count,
            },
            path,
        )

    def _load_weights(self, path: Path) -> None:
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        if "optimizer_state_dict" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self._update_count = int(checkpoint.get("update_count", 0))
        print(f"Loaded PPO weights from {path}")

    def on_run_step(self, iface: TMInterface, time: int) -> None:
        super().on_run_step(iface, time)
        if self.finished:
            return
        if time < 0 or self.last_feat is None:
            iface.set_input_state(
                accelerate=True,
                sim_clear_buffer=True,
            )
            return

        state = iface.get_simulation_state()
        current_feat = self.last_feat
        current_obs = self._feature_to_obs(current_feat)
        is_finished = bool(self.finished and state.race_time == self.finish_time)
        is_timed_out = bool(
            state.race_time >= self.max_episode_time_ms and not is_finished
        )

        if (
            self._pending_obs is not None
            and self._pending_action is not None
            and self._pending_log_prob is not None
            and self._pending_value is not None
            and self._pending_feat is not None
        ):
            action_state = InputState(
                gas=float(self._pending_action[0]), steer=float(self._pending_action[1])
            )
            reward = self.reward_calculator.calculate(
                previous_feat=self._pending_feat,
                current_feat=current_feat,
                action=action_state,
                current_time_ms=state.race_time,
                done=is_finished,
            )
            self._episode_return += reward
            self._episode_length += 1
            self._append_transition(
                obs=self._pending_obs,
                action=self._pending_action,
                log_prob=self._pending_log_prob,
                reward=reward,
                done=is_finished or is_timed_out,
                value=self._pending_value,
            )

        if is_finished or is_timed_out:
            self._maybe_train(force=True)

            if is_finished:
                self._total_game_time += state.race_time
                elapsed_real_time = systime.time() - self._script_start_time
                print(
                    f"Episode finished: total_game_time={self._total_game_time}ms, total_real_time={elapsed_real_time:.2f}s, "
                    f"return={self._episode_return:.2f}, length={self._episode_length}"
                )
            self.on_registered(iface)
            return

        action, log_prob, value = self._sample_action(current_obs)
        self._pending_obs = current_obs
        self._pending_action = action
        self._pending_log_prob = log_prob
        self._pending_value = value
        self._pending_feat = current_feat

        iface.set_input_state(
            **InputState(
                gas=float(action[0]), steer=round(action[1])
            ).to_binary_tm_input(),
            sim_clear_buffer=True,
        )
