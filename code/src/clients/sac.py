from dataclasses import fields
from pathlib import Path
import time as systime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tminterface.interface import TMInterface

from clients.base_agent import BaseAgentClient
from feature import FeatureVector
from state import InputState

# Note: metric collection/publishing is implemented in BaseAgentClient.
# SAC already publishes NN-specific metrics (alpha, qf losses) and will
# benefit from the base agent's episode/train/eval metrics without further changes.

_VECTOR_FIELDS = {
    "velocity_local",
    "position_delta_local",
    "to_centerline_local",
}


def _feature_dim() -> int:
    return sum(
        2 if field.name in _VECTOR_FIELDS else 1 for field in fields(FeatureVector)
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
        self.fc_mean = nn.Linear(256, action_dim)
        self.fc_log_std = nn.Linear(256, action_dim)
        self.log_std_min = -5.0
        self.log_std_max = 2.0

    def _distribution(
        self, obs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.distributions.Normal]:
        x = F.relu(self.fc1(obs))
        x = F.relu(self.fc2(x))
        mean = self.fc_mean(x)
        log_std = self.fc_log_std(x).clamp(self.log_std_min, self.log_std_max)
        distribution = torch.distributions.Normal(mean, log_std.exp())
        return mean, log_std, distribution

    def get_action_and_log_prob(
        self,
        obs: torch.Tensor,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mean, _, distribution = self._distribution(obs)
        if deterministic:
            pre_tanh_action = mean
        else:
            pre_tanh_action = distribution.rsample()
        action = torch.tanh(pre_tanh_action)
        log_prob = distribution.log_prob(pre_tanh_action).sum(-1)
        log_prob -= torch.log(1 - action.pow(2) + 1e-6).sum(-1)

        return action, log_prob


class SACClient(BaseAgentClient):
    def __init__(
        self,
        centerline_path: Path,
        track_path: Path,
        simulation_speed: float = 1.0,
        deterministic: bool = False,
        weights_path: Path | None = None,
        save_every_n_env_steps: int = 10_000,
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

        self.gamma = 0.995
        self.tau = 0.005
        self.learning_rate = 3e-4
        self.buffer_size = int(1e5)
        self.batch_size = 256
        self.learning_starts = 20_000
        self.train_frequency = 6
        self.actor_train_every_n_env_steps = 6
        self.gradient_steps = 2
        self.print_every_updates = 10
        self.autotune = True
        self.save_every_n_env_steps = max(1, int(save_every_n_env_steps))

        obs_dim = _feature_dim()
        action_dim = 2

        self.replay_buffer = ReplayBuffer(self.buffer_size, obs_dim, action_dim)

        self.actor = Actor(obs_dim, action_dim).to(self.device)
        self.qf1 = QNetwork(obs_dim, action_dim).to(self.device)
        self.qf2 = QNetwork(obs_dim, action_dim).to(self.device)
        self.qf1_target = QNetwork(obs_dim, action_dim).to(self.device)
        self.qf2_target = QNetwork(obs_dim, action_dim).to(self.device)
        self.qf1_target.load_state_dict(self.qf1.state_dict())
        self.qf2_target.load_state_dict(self.qf2.state_dict())

        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=self.learning_rate
        )
        self.qf1_optimizer = torch.optim.Adam(
            self.qf1.parameters(), lr=self.learning_rate
        )
        self.qf2_optimizer = torch.optim.Adam(
            self.qf2.parameters(), lr=self.learning_rate
        )

        self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=self.learning_rate)
        self.target_entropy = -float(action_dim)

        self._global_step = 0
        self._last_qf1_loss: float | None = None
        self._last_qf2_loss: float | None = None
        self._last_actor_loss: float | None = None
        self._last_alpha_loss: float | None = None
        self._last_alpha: float = float(self.log_alpha.exp().item())

        if self.weights_path is not None and self.weights_path.exists():
            self._load_weights(self.weights_path)

    def _feature_to_obs(self, feat: FeatureVector) -> np.ndarray:
        return feat.to_flat_numpy(dtype=np.float32)

    def _obs_to_tensor(self, obs: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(obs).to(self.device).unsqueeze(0)

    def _sample_action(self, obs: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            action_tensor, _ = self.actor.get_action_and_log_prob(
                self._obs_to_tensor(obs),
                deterministic=self.deterministic,
            )
        return action_tensor.squeeze(0).cpu().numpy().astype(np.float32)

    def _soft_update(self, source: nn.Module, target: nn.Module) -> None:
        for source_param, target_param in zip(source.parameters(), target.parameters()):
            target_param.data.copy_(
                self.tau * source_param.data + (1.0 - self.tau) * target_param.data
            )

    def _alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

    def _train_step(self) -> None:
        observations, next_observations, actions, rewards, dones = (
            self.replay_buffer.sample(self.batch_size, self.device)
        )

        with torch.no_grad():
            next_actions, next_log_prob = self.actor.get_action_and_log_prob(
                next_observations,
                deterministic=False,
            )
            next_qf1 = self.qf1_target(next_observations, next_actions).view(-1)
            next_qf2 = self.qf2_target(next_observations, next_actions).view(-1)
            next_q = torch.min(next_qf1, next_qf2) - self._alpha() * next_log_prob
            target_q = rewards + (1.0 - dones) * self.gamma * next_q

        current_qf1 = self.qf1(observations, actions).view(-1)
        current_qf2 = self.qf2(observations, actions).view(-1)
        qf1_loss = F.mse_loss(current_qf1, target_q)
        qf2_loss = F.mse_loss(current_qf2, target_q)

        self.qf1_optimizer.zero_grad()
        qf1_loss.backward()
        self.qf1_optimizer.step()

        self.qf2_optimizer.zero_grad()
        qf2_loss.backward()
        self.qf2_optimizer.step()

        actor_loss_value = None
        alpha_loss_value = None
        if self._global_step >= self.learning_starts:
            should_update_policy = (
                self._global_step % self.actor_train_every_n_env_steps == 0
            )
            if should_update_policy:
                new_actions, log_prob = self.actor.get_action_and_log_prob(
                    observations,
                    deterministic=False,
                )
                qf1_pi = self.qf1(observations, new_actions).view(-1)
                qf2_pi = self.qf2(observations, new_actions).view(-1)
                min_qf_pi = torch.min(qf1_pi, qf2_pi)
                actor_loss = (self._alpha() * log_prob - min_qf_pi).mean()

                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                self.actor_optimizer.step()
                actor_loss_value = float(actor_loss.item())
                self._last_actor_loss = actor_loss_value

                if self.autotune:
                    _, log_prob = self.actor.get_action_and_log_prob(
                        observations,
                        deterministic=False,
                    )
                    alpha_loss = (
                        -(
                            self.log_alpha.exp()
                            * (log_prob + self.target_entropy).detach()
                        )
                    ).mean()
                    self.alpha_optimizer.zero_grad()
                    alpha_loss.backward()
                    self.alpha_optimizer.step()
                    alpha_loss_value = float(alpha_loss.item())
                    self._last_alpha_loss = alpha_loss_value
                    self._last_alpha = float(self._alpha().item())

            self._soft_update(self.qf1, self.qf1_target)
            self._soft_update(self.qf2, self.qf2_target)

        self._last_qf1_loss = float(qf1_loss.item())
        self._last_qf2_loss = float(qf2_loss.item())
        self._update_count += 1

        if (
            self._update_count % self.print_every_updates == 0
            and self._episode_length > 0
        ):
            actor_loss_text = (
                "n/a" if actor_loss_value is None else f"{actor_loss_value:.4f}"
            )
            alpha_loss_text = (
                "n/a" if alpha_loss_value is None else f"{alpha_loss_value:.4f}"
            )
            print(
                "SAC update "
                f"{self._update_count}: "
                f"qf1_loss={qf1_loss.item():.4f}, "
                f"qf2_loss={qf2_loss.item():.4f}, "
                f"actor_loss={actor_loss_text}, "
                f"alpha={self._alpha().item():.4f}, "
                f"alpha_loss={alpha_loss_text}, "
                f"buffer={len(self.replay_buffer)}, "
                f"episode_return={self._episode_return:.2f}, "
                f"episode_length={self._episode_length}"
            )

        try:
            self.publish_nn_metrics(
                {
                    "alpha": float(self._alpha().item()),
                    "qf1_loss": float(qf1_loss.item()),
                    "qf2_loss": float(qf2_loss.item()),
                }
            )
        except Exception:
            pass

    def _maybe_train_force(self, force: bool = False) -> None:
        if len(self.replay_buffer) < self.batch_size:
            return

        if self._global_step < self.learning_starts:
            return

        if self._global_step % self.train_frequency != 0 and not force:
            return

        updates = self.gradient_steps if force else 1
        for _ in range(max(1, updates)):
            if len(self.replay_buffer) < self.batch_size:
                break
            self._train_step()

    def _maybe_train(self, force: bool = False) -> None:
        if len(self.replay_buffer) < self.batch_size:
            return

        if not force and self._global_step < self.learning_starts:
            return

        if not force and self._global_step % self.train_frequency != 0:
            return

        updates = self.gradient_steps if force else 1
        for _ in range(max(1, updates)):
            if len(self.replay_buffer) < self.batch_size:
                break
            self._train_step()

    def _store_transition(
        self,
        *,
        obs,
        action,
        log_prob=None,
        reward: float,
        done: bool,
        value=None,
        next_obs=None,
    ):
        self.replay_buffer.add(
            obs=obs,
            next_obs=next_obs,
            action=action,
            reward=reward,
            done=done,
        )

        self._global_step += 1

        if (
            self.weights_path is not None
            and self._global_step % self.save_every_n_env_steps == 0
        ):
            self._save_weights(self.weights_path)

        self._maybe_train()

    def _print_episode_summary(self, *, finished: bool, timed_out: bool) -> None:
        if self._episode_length == 0:
            return
        result = "finished" if finished else "timed_out"
        mean_step_reward = self._episode_return / max(1, self._episode_length)
        qf1_loss_text = (
            "n/a" if self._last_qf1_loss is None else f"{self._last_qf1_loss:.4f}"
        )
        qf2_loss_text = (
            "n/a" if self._last_qf2_loss is None else f"{self._last_qf2_loss:.4f}"
        )
        actor_loss_text = (
            "n/a" if self._last_actor_loss is None else f"{self._last_actor_loss:.4f}"
        )
        alpha_loss_text = (
            "n/a" if self._last_alpha_loss is None else f"{self._last_alpha_loss:.4f}"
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
            f"qf1_loss={qf1_loss_text}, "
            f"qf2_loss={qf2_loss_text}, "
            f"actor_loss={actor_loss_text}, "
            f"alpha={self._alpha().item():.4f}, "
            f"alpha_loss={alpha_loss_text}, "
            f"total_game_time_ms={self._total_game_time}, "
            f"elapsed_real_time_s={elapsed_real_time:.2f}"
        )

    def _save_weights(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "actor_state_dict": self.actor.state_dict(),
                "qf1_state_dict": self.qf1.state_dict(),
                "qf2_state_dict": self.qf2.state_dict(),
                "qf1_target_state_dict": self.qf1_target.state_dict(),
                "qf2_target_state_dict": self.qf2_target.state_dict(),
                "actor_optimizer_state_dict": self.actor_optimizer.state_dict(),
                "qf1_optimizer_state_dict": self.qf1_optimizer.state_dict(),
                "qf2_optimizer_state_dict": self.qf2_optimizer.state_dict(),
                "alpha_optimizer_state_dict": self.alpha_optimizer.state_dict(),
                "log_alpha": self.log_alpha.detach().cpu(),
                "global_step": self._global_step,
                "update_count": self._update_count,
            },
            path,
        )

    def _load_weights(self, path: Path) -> None:
        checkpoint = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(checkpoint["actor_state_dict"])
        self.qf1.load_state_dict(checkpoint["qf1_state_dict"])
        self.qf2.load_state_dict(checkpoint["qf2_state_dict"])
        self.qf1_target.load_state_dict(
            checkpoint.get("qf1_target_state_dict", checkpoint["qf1_state_dict"])
        )
        self.qf2_target.load_state_dict(
            checkpoint.get("qf2_target_state_dict", checkpoint["qf2_state_dict"])
        )
        if "actor_optimizer_state_dict" in checkpoint:
            self.actor_optimizer.load_state_dict(
                checkpoint["actor_optimizer_state_dict"]
            )
        if "qf1_optimizer_state_dict" in checkpoint:
            self.qf1_optimizer.load_state_dict(checkpoint["qf1_optimizer_state_dict"])
        if "qf2_optimizer_state_dict" in checkpoint:
            self.qf2_optimizer.load_state_dict(checkpoint["qf2_optimizer_state_dict"])
        if "alpha_optimizer_state_dict" in checkpoint:
            self.alpha_optimizer.load_state_dict(
                checkpoint["alpha_optimizer_state_dict"]
            )
        if "log_alpha" in checkpoint:
            self.log_alpha.data.copy_(checkpoint["log_alpha"].to(self.device))
        self._global_step = int(checkpoint.get("global_step", 0))
        self._update_count = int(checkpoint.get("update_count", 0))
        self._last_alpha = float(self._alpha().item())
        print(f"Loaded SAC weights from {path}")

    def on_run_step(self, iface: TMInterface, time: int) -> None:
        super().on_run_step(iface, time)
        if self.finished:
            return
        if time < 0 or self.last_feat is None:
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
            self._handle_episode_end(
                state,
                finished=is_finished,
                timed_out=(is_timed_out or is_stalled),
                stalled=is_stalled,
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

    def _on_episode_end(self, *, finished: bool, timed_out: bool) -> None:
        self._print_episode_summary(finished=finished, timed_out=timed_out)
