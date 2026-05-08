from dataclasses import fields
from pathlib import Path
from typing import Any
import time as systime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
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
    return sum(
        3 if field.name in _VECTOR_FIELDS else 1 for field in fields(FeatureVector)
    )


class ReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int, action_dim: int):
        self.capacity = int(capacity)
        self.observations = np.zeros((self.capacity, obs_dim), dtype=np.float32)
        self.next_observations = np.zeros((self.capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros((self.capacity, action_dim), dtype=np.float32)
        self.rewards = np.zeros((self.capacity,), dtype=np.float32)
        self.dones = np.zeros((self.capacity,), dtype=np.float32)
        self.position = 0
        self.size = 0

    def add(
        self,
        obs: np.ndarray,
        next_obs: np.ndarray,
        action: np.ndarray,
        reward: float,
        done: bool,
    ) -> None:
        idx = self.position
        self.observations[idx] = obs
        self.next_observations[idx] = next_obs
        self.actions[idx] = action
        self.rewards[idx] = float(reward)
        self.dones[idx] = float(done)

        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(
        self,
        batch_size: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        indices = np.random.randint(0, self.size, size=batch_size)
        observations = torch.as_tensor(self.observations[indices], device=device)
        next_observations = torch.as_tensor(
            self.next_observations[indices], device=device
        )
        actions = torch.as_tensor(self.actions[indices], device=device)
        rewards = torch.as_tensor(self.rewards[indices], device=device)
        dones = torch.as_tensor(self.dones[indices], device=device)
        return observations, next_observations, actions, rewards, dones

    def __len__(self) -> int:
        return self.size


class QNetwork(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(obs_dim + action_dim, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, 1)

    def forward(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        x = torch.cat([obs, action], dim=1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


class Actor(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(obs_dim, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc_mu = nn.Linear(256, action_dim)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(obs))
        x = F.relu(self.fc2(x))
        return torch.tanh(self.fc_mu(x))


class DDPGClient(FeatureExtractionClient):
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

        self.gamma = 0.99
        self.tau = 0.005
        self.learning_rate = 3e-4
        self.buffer_size = int(1e6)
        self.batch_size = 1024
        self.exploration_noise = 0.1
        self.learning_starts = 10_000
        self.policy_frequency = 2
        self.train_frequency = 8
        self.gradient_steps = 2
        self.print_every_updates = 10000

        obs_dim = _feature_dim()
        action_dim = 2

        self.reward_calculator = TrackRewardCalculator()
        self.replay_buffer = ReplayBuffer(self.buffer_size, obs_dim, action_dim)

        self.actor = Actor(obs_dim, action_dim).to(self.device)
        self.qf = QNetwork(obs_dim, action_dim).to(self.device)
        self.target_actor = Actor(obs_dim, action_dim).to(self.device)
        self.qf_target = QNetwork(obs_dim, action_dim).to(self.device)
        self.target_actor.load_state_dict(self.actor.state_dict())
        self.qf_target.load_state_dict(self.qf.state_dict())

        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=self.learning_rate
        )
        self.q_optimizer = torch.optim.Adam(self.qf.parameters(), lr=self.learning_rate)

        self._pending_obs: np.ndarray | None = None
        self._pending_action: np.ndarray | None = None
        self._pending_feat: Any | None = None
        self._global_step = 0
        self._update_count = 0
        self._episode_return = 0.0
        self._episode_length = 0
        self._script_start_time = systime.time()
        self._total_game_time = 0
        self._episode_count = 0

        self._last_q_loss: float | None = None
        self._last_actor_loss: float | None = None
        self._last_q_value: float | None = None

        if self.weights_path is not None and self.weights_path.exists():
            self._load_weights(self.weights_path)

    def on_registered(self, iface: TMInterface) -> None:
        super().on_registered(iface)
        self.reward_calculator.reset()
        self._pending_obs = None
        self._pending_action = None
        self._pending_feat = None
        self._episode_return = 0.0
        self._episode_length = 0

    def on_deregistered(self, iface):
        if self.weights_path is not None:
            self._save_weights(self.weights_path)
        super().on_deregistered(iface)

    def _feature_to_obs(self, feat: FeatureVector) -> np.ndarray:
        return feat.to_flat_numpy(dtype=np.float32)

    def _obs_to_tensor(self, obs: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(obs).to(self.device).unsqueeze(0)

    def _sample_action(self, obs: np.ndarray) -> np.ndarray:
        if self._global_step < self.learning_starts and not self.deterministic:
            return np.random.uniform(-1.0, 1.0, size=(2,)).astype(np.float32)

        with torch.no_grad():
            action = self.actor(self._obs_to_tensor(obs)).squeeze(0).cpu().numpy()

        if not self.deterministic:
            action += np.random.normal(0.0, self.exploration_noise, size=action.shape)

        return np.clip(action, -1.0, 1.0).astype(np.float32)

    def _train_step(self) -> None:
        observations, next_observations, actions, rewards, dones = (
            self.replay_buffer.sample(
                self.batch_size,
                self.device,
            )
        )

        with torch.no_grad():
            next_state_actions = self.target_actor(next_observations)
            qf_next_target = self.qf_target(next_observations, next_state_actions).view(
                -1
            )
            next_q_value = rewards + (1.0 - dones) * self.gamma * qf_next_target

        qf_values = self.qf(observations, actions).view(-1)
        qf_loss = F.mse_loss(qf_values, next_q_value)
        self._last_q_loss = float(qf_loss.item())
        self._last_q_value = float(qf_values.mean().item())

        self.q_optimizer.zero_grad()
        qf_loss.backward()
        self.q_optimizer.step()

        actor_loss_value = None
        if self._global_step % self.policy_frequency == 0:
            actor_loss = -self.qf(observations, self.actor(observations)).mean()
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()
            actor_loss_value = float(actor_loss.item())
            self._last_actor_loss = actor_loss_value

            for param, target_param in zip(
                self.actor.parameters(), self.target_actor.parameters()
            ):
                target_param.data.copy_(
                    self.tau * param.data + (1.0 - self.tau) * target_param.data
                )
            for param, target_param in zip(
                self.qf.parameters(), self.qf_target.parameters()
            ):
                target_param.data.copy_(
                    self.tau * param.data + (1.0 - self.tau) * target_param.data
                )

        self._update_count += 1
        if self.weights_path is not None and self._update_count % 500 == 0:
            self._save_weights(self.weights_path)

        if self._update_count % self.print_every_updates == 0:
            actor_loss_text = (
                "n/a" if actor_loss_value is None else f"{actor_loss_value:.4f}"
            )
            print(
                "DDPG update "
                f"{self._update_count}: "
                f"q_loss={qf_loss.item():.4f}, "
                f"q_val={qf_values.mean().item():.4f}, "
                f"actor_loss={actor_loss_text}, "
                f"buffer={len(self.replay_buffer)}, "
                f"episode_return={self._episode_return:.2f}, "
                f"episode_length={self._episode_length}"
            )

    def _maybe_train(self) -> None:
        # Default behavior: follow regular training schedule.
        self._maybe_train_force(False)

    def _maybe_train_force(self, force: bool = False) -> None:
        # When not forcing, respect learning_starts and train_frequency.
        if not force:
            if self._global_step <= self.learning_starts:
                return
            if self._global_step % self.train_frequency != 0:
                return

        # Always require at least one full batch to perform training.
        if len(self.replay_buffer) < self.batch_size:
            return

        for _ in range(self.gradient_steps):
            self._train_step()

    def _print_episode_summary(self, *, finished: bool, timed_out: bool) -> None:
        if self._episode_length == 0:
            return
        self._episode_count += 1
        result = "finished" if finished else "timed_out"
        mean_step_reward = self._episode_return / max(1, self._episode_length)
        q_loss_text = "n/a" if self._last_q_loss is None else f"{self._last_q_loss:.4f}"
        actor_loss_text = (
            "n/a" if self._last_actor_loss is None else f"{self._last_actor_loss:.4f}"
        )
        q_value_text = (
            "n/a" if self._last_q_value is None else f"{self._last_q_value:.4f}"
        )

        elapsed_real_time = systime.time() - self._script_start_time
        print(
            "Episode "
            f"{self._episode_count} [{result}] "
            f"return={self._episode_return:.2f}, "
            f"length={self._episode_length}, "
            f"mean_step_reward={mean_step_reward:.4f}, "
            f"replay_size={len(self.replay_buffer)}, "
            f"global_step={self._global_step}, "
            f"updates={self._update_count}, "
            f"q_loss={q_loss_text}, "
            f"actor_loss={actor_loss_text}, "
            f"q_value={q_value_text}, "
            f"total_game_time_ms={self._total_game_time}, "
            f"elapsed_real_time_s={elapsed_real_time:.2f}"
        )

    def _save_weights(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "actor_state_dict": self.actor.state_dict(),
                "qf_state_dict": self.qf.state_dict(),
                "target_actor_state_dict": self.target_actor.state_dict(),
                "qf_target_state_dict": self.qf_target.state_dict(),
                "actor_optimizer_state_dict": self.actor_optimizer.state_dict(),
                "q_optimizer_state_dict": self.q_optimizer.state_dict(),
                "global_step": self._global_step,
                "update_count": self._update_count,
            },
            path,
        )

    def _load_weights(self, path: Path) -> None:
        checkpoint = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(checkpoint["actor_state_dict"])
        self.qf.load_state_dict(checkpoint["qf_state_dict"])
        self.target_actor.load_state_dict(
            checkpoint.get("target_actor_state_dict", checkpoint["actor_state_dict"])
        )
        self.qf_target.load_state_dict(
            checkpoint.get("qf_target_state_dict", checkpoint["qf_state_dict"])
        )
        if "actor_optimizer_state_dict" in checkpoint:
            self.actor_optimizer.load_state_dict(
                checkpoint["actor_optimizer_state_dict"]
            )
        if "q_optimizer_state_dict" in checkpoint:
            self.q_optimizer.load_state_dict(checkpoint["q_optimizer_state_dict"])
        self._global_step = int(checkpoint.get("global_step", 0))
        self._update_count = int(checkpoint.get("update_count", 0))
        print(f"Loaded DDPG weights from {path}")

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
            and self._pending_feat is not None
        ):
            action_state = InputState(
                gas=float(self._pending_action[0]),
                steer=float(self._pending_action[1]),
            )
            reward = self.reward_calculator.calculate(
                previous_feat=self._pending_feat,
                current_feat=current_feat,
                action=action_state,
                current_time_ms=state.race_time,
                done=is_finished,
            )
            done = is_finished or is_timed_out
            self.replay_buffer.add(
                obs=self._pending_obs,
                next_obs=current_obs,
                action=self._pending_action,
                reward=reward,
                done=done,
            )

            self._episode_return += reward
            self._episode_length += 1
            self._global_step += 1
            self._maybe_train()

        if is_finished or is_timed_out:
            # Ensure any pending/needed training runs before resetting the episode.
            self._maybe_train_force(force=True)

            if is_finished:
                self._total_game_time += state.race_time
            self._print_episode_summary(
                finished=is_finished,
                timed_out=is_timed_out,
            )
            self.on_registered(iface)
            return

        action = self._sample_action(current_obs)
        self._pending_obs = current_obs
        self._pending_action = action
        self._pending_feat = current_feat

        iface.set_input_state(
            **InputState(gas=float(action[0]), steer=float(action[1])).to_tm_input(),
            sim_clear_buffer=True,
        )
