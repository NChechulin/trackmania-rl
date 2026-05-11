from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any
import time as systime

import numpy as np
import torch
import torch.nn as nn
from tminterface.interface import TMInterface

from clients.base_agent import BaseAgentClient
from clients.reward import TrackRewardCalculator
from feature import FeatureVector
from state import InputState

_VECTOR_FIELDS = {
    "velocity_local",
    "position_delta_local",
    "to_centerline_local",
}


def _feature_dim() -> int:
    return sum(
        2 if field.name in _VECTOR_FIELDS else 1 for field in fields(FeatureVector)
    )


def _layer_init(
    layer: nn.Linear, std: float = np.sqrt(2), bias_const: float = 0.0
) -> nn.Linear:
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class ActorCritic(nn.Module):
    """Actor-Critic network for A3C with shared backbone."""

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
        mean = self.actor_mean(features)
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


class A3CClient(BaseAgentClient):
    """A3C (Asynchronous Advantage Actor-Critic) agent client.

    Implements cleanrl-style A3C with rollout-based training using GAE.
    Updates happen after collecting a fixed-size rollout without PPO clipping.
    """

    def __init__(
        self,
        centerline_path: Path,
        track_path: Path,
        simulation_speed: float = 1.0,
        deterministic: bool = False,
        weights_path: Path | None = None,
        device: str | None = None,
        max_episode_time_ms: int = 45_000,
        tb_log_dir: Path | None = None,
    ) -> None:
        super().__init__(
            centerline_path=centerline_path,
            track_path=track_path,
            simulation_speed=simulation_speed,
            deterministic=deterministic,
            weights_path=weights_path,
            device=device,
            max_episode_time_ms=max_episode_time_ms,
            tb_log_dir=tb_log_dir,
        )

        # A3C hyperparameters
        self.gamma = 0.99  # discount factor
        self.gae_lambda = 0.95  # GAE lambda for advantage estimation
        self.entropy_coef = 0.0003  # lower entropy coefficient than PPO (A3C is less exploration-focused)
        self.value_coef = 0.75  # value loss coefficient
        self.max_grad_norm = 1.0  # gradient clipping
        self.rollout_size = 1024  # smaller rollout than PPO since A3C is simpler
        self.learning_rate = 3e-4
        self.print_every_updates = 1

        # Trajectory collection
        self.rollout = RolloutBatch()

        # Model initialization
        self.model = ActorCritic(_feature_dim()).to(self.device)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=self.learning_rate, eps=1e-5
        )

        # Training counters
        self._update_count = 0

        # Load weights if provided
        if self.weights_path is not None and self.weights_path.exists():
            self._load_weights(self.weights_path)

    def _feature_to_obs(self, feat: FeatureVector) -> np.ndarray:
        """Convert feature vector to observation array."""
        return feat.to_flat_numpy(dtype=np.float32)

    def _obs_to_tensor(self, obs: np.ndarray) -> torch.Tensor:
        """Convert observation to tensor and add batch dimension."""
        return torch.from_numpy(obs).to(self.device).unsqueeze(0)

    def _sample_action(self, obs: np.ndarray) -> tuple[np.ndarray, float, float]:
        """Sample action from policy and return action, log_prob, and value estimate."""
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
        """Append transition to rollout buffer."""
        self.rollout.observations.append(obs)
        self.rollout.actions.append(action)
        self.rollout.log_probs.append(log_prob)
        self.rollout.rewards.append(reward)
        self.rollout.dones.append(done)
        self.rollout.values.append(value)

    def _store_transition(self, **kwargs):
        """Store transition (compatibility wrapper)."""
        self._append_transition(
            kwargs.get("obs"),
            kwargs.get("action"),
            kwargs.get("log_prob"),
            kwargs.get("reward"),
            kwargs.get("done"),
            kwargs.get("value"),
        )

    def _maybe_train(self, force: bool = False) -> None:
        """Perform training update if rollout buffer is full."""
        if not force and len(self.rollout) < self.rollout_size:
            return
        if force and len(self.rollout) < 8:
            return

        # Convert rollout to tensors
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

        # Compute advantages using GAE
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
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
            returns = advantages + values

        # A3C: single pass through data (no epochs or minibatches like PPO)
        # This is the key difference from PPO - simpler, more straightforward updates
        _, new_log_prob, entropy, new_value = self.model.get_action_and_value(
            obs,
            actions,
            deterministic=False,
        )

        # Policy loss: -sum(advantages * log_prob)
        # No clipping like PPO - this is classic advantage actor-critic
        policy_loss = -(advantages * new_log_prob).mean()

        # Value loss: MSE between predicted and actual returns
        new_value = new_value.view(-1)
        value_loss = 0.5 * (returns - new_value).pow(2).mean()

        # Entropy regularization for exploration
        entropy_loss = entropy.mean()

        # Combined loss
        loss = (
            policy_loss
            + self.value_coef * value_loss
            - self.entropy_coef * entropy_loss
        )

        # Optimization step
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
        self.optimizer.step()

        # Update counter and logging
        self._update_count += 1

        # Calculate statistics for monitoring
        explained_variance = self._explained_variance(returns, values)
        policy_loss_val = float(policy_loss.item())
        value_loss_val = float(value_loss.item())
        entropy_loss_val = float(entropy_loss.item())

        # Publish metrics to tensorboard
        try:
            td_errors = (returns - values).cpu().numpy()
            value_mean = (
                float(values.mean().cpu().numpy()) if values.numel() > 0 else 0.0
            )
            value_std = float(values.std().cpu().numpy()) if values.numel() > 0 else 0.0
            if self.writer is not None:
                self.writer.add_scalar(
                    "train/td_error_mean", float(td_errors.mean()), self._update_count
                )
                self.writer.add_scalar(
                    "train/td_error_std", float(td_errors.std()), self._update_count
                )
                self.writer.add_scalar(
                    "train/value_mean", float(value_mean), self._update_count
                )
                self.writer.add_scalar(
                    "train/value_std", float(value_std), self._update_count
                )
        except Exception:
            pass

        # Save weights
        if self.weights_path is not None:
            self._save_weights(self.weights_path)

        # Periodic print statements
        if self._update_count % self.print_every_updates == 0:
            print(
                "A3C update "
                f"{self._update_count}: "
                f"loss_pi={policy_loss_val:.4f}, "
                f"loss_v={value_loss_val:.4f}, "
                f"entropy={entropy_loss_val:.4f}, "
                f"explained_var={explained_variance:.4f}, "
                f"episode_return={self._episode_return:.2f}, "
                f"episode_length={self._episode_length}"
            )

        self.rollout.clear()

        # Publish NN-specific metrics
        try:
            self.publish_nn_metrics({})
        except Exception:
            pass

    @staticmethod
    def _explained_variance(returns: torch.Tensor, values: torch.Tensor) -> float:
        """Calculate explained variance of value predictions."""
        variance_returns = torch.var(returns, unbiased=False)
        if variance_returns.item() == 0.0:
            return 0.0
        return float(
            1.0 - torch.var(returns - values, unbiased=False) / variance_returns
        )

    def _save_weights(self, path: Path) -> None:
        """Save model weights and optimizer state."""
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
        """Load model weights and optimizer state."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        if "optimizer_state_dict" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self._update_count = int(checkpoint.get("update_count", 0))
        print(f"Loaded A3C weights from {path}")

    def on_run_step(self, iface: TMInterface, time: int) -> None:
        """Main simulation step callback."""
        super().on_run_step(iface, time)
        if self.finished:
            return
        if time < 500 or self.last_feat is None:
            iface.set_input_state(
                gas=-65536,
                sim_clear_buffer=True,
            )
            return

        state = iface.get_simulation_state()
        current_feat = self.last_feat
        current_obs = self._feature_to_obs(current_feat)

        # Check for progress stall using base class helper
        current_progress = float(current_feat.track_progress)
        is_stalled = self._check_for_progress_stall(current_progress, state.race_time)

        is_finished = bool(self.finished and state.race_time == self.finish_time)
        is_timed_out = bool(
            state.race_time >= self.max_episode_time_ms and not is_finished
        )

        # Process pending transition (reward calculation + storage)
        self._process_pending_transition(
            state,
            current_feat,
            current_obs,
            is_finished or is_stalled,
            is_timed_out or is_stalled,
        )

        # Apply penalty for early stop due to stall
        if is_stalled:
            self._apply_early_stop_penalty()

        if is_finished or is_timed_out or is_stalled:
            # Ensure final training + metrics
            self._handle_episode_end(
                state,
                finished=is_finished,
                timed_out=(is_timed_out or is_stalled),
                stalled=is_stalled,
            )
            # Reset via base behavior
            self.on_registered(iface)
            return

        # Sample action from policy
        action, log_prob, value = self._sample_action(current_obs)
        self._pending_obs = current_obs
        self._pending_action = action
        self._pending_log_prob = log_prob
        self._pending_value = value
        self._pending_feat = current_feat

        # Execute action in simulator
        iface.set_input_state(
            **InputState(gas=float(action[0]), steer=float(action[1])).to_tm_input(),
            sim_clear_buffer=True,
        )

    def _on_episode_end(self, *, finished: bool, timed_out: bool) -> None:
        """Called at end of episode."""
        if self._episode_length == 0:
            return
        elapsed_real_time = systime.time() - self._script_start_time
        if finished:
            status = "FINISHED"
        elif self._is_episode_stalled:
            status = "STALLED (no progress for 3s)"
        else:
            status = "TIMEOUT"
        flag = "EVAL" if self.deterministic else "TRAIN"
        print(
            f"[{flag}] Episode {status}: real_time={elapsed_real_time:.2f}s, "
            f"return={self._episode_return:.2f}, length={self._episode_length}"
        )
