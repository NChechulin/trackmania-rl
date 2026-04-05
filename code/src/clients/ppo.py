from pathlib import Path
from datetime import datetime

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from tminterface.interface import TMInterface

from feature import FeatureVector

from .feature import FeatureExtractionClient
from .ppo_policy import PPOAgent


class PPOClient(FeatureExtractionClient):
    ppo_agent: PPOAgent | None

    def __init__(
        self,
        centerline_path: Path,
        simulation_speed: float = 1.0,
        model_path: Path | None = None,
        deterministic: bool = False,
        max_episode_time_ms: int = 45_000,
        save_every_episodes: int = 10,
        tensorboard_log_dir: Path | None = None,
        enable_tensorboard: bool = True,
        tb_step_log_interval: int = 10,
    ):
        super().__init__(
            centerline_path=centerline_path,
            simulation_speed=simulation_speed,
        )
        self.ppo_agent = None
        self.model_path = model_path
        self.deterministic = deterministic
        self.max_episode_time_ms = max_episode_time_ms
        self.save_every_episodes = save_every_episodes
        self.enable_tensorboard = enable_tensorboard
        self.tb_step_log_interval = max(1, int(tb_step_log_interval))
        self.episode_idx = 0
        self.total_steps = 0

        self._pending_transition = None
        self._rollout_obs = []
        self._rollout_actions = []
        self._rollout_log_probs = []
        self._rollout_values = []
        self._rollout_rewards = []
        self._rollout_dones = []
        self._episode_reward = 0.0
        self._stuck_steps = 0
        self._stuck_speed_threshold = 8.0
        self._stuck_progress_eps = 1e-3
        self._max_stuck_steps = 200 # 2 seconds at 10ms step time
        self._prev_action = None
        self._steer_flip_deadzone = 0.15
        self._steer_flip_penalty_weight = 0.2

        if tensorboard_log_dir is None:
            run_name = datetime.now().strftime("%Y%m%d-%H%M%S")
            self.tensorboard_log_dir = Path("runs") / f"ppo-{run_name}"
        else:
            self.tensorboard_log_dir = tensorboard_log_dir

        self.tb_writer = (
            SummaryWriter(log_dir=str(self.tensorboard_log_dir))
            if self.enable_tensorboard
            else None
        )

    def _reset_rollout(self):
        self._pending_transition = None
        self._rollout_obs = []
        self._rollout_actions = []
        self._rollout_log_probs = []
        self._rollout_values = []
        self._rollout_rewards = []
        self._rollout_dones = []
        self._episode_reward = 0.0
        self._stuck_steps = 0
        self._prev_action = None

    def _steer_flip_penalty(
        self,
        prev_action: torch.Tensor | None,
        curr_action: torch.Tensor,
    ) -> tuple[float, float]:
        if prev_action is None:
            return 0.0, 0.0

        prev_steer = float(prev_action[0].item())
        curr_steer = float(curr_action[0].item())

        # Ignore tiny steering values to avoid penalizing harmless jitter.
        if (
            abs(prev_steer) < self._steer_flip_deadzone
            or abs(curr_steer) < self._steer_flip_deadzone
        ):
            return 0.0, 0.0

        if prev_steer * curr_steer < 0.0:
            flip_intensity = min(abs(prev_steer), abs(curr_steer))
            return self._steer_flip_penalty_weight * flip_intensity, 1.0

        return 0.0, 0.0

    def _init_agent_if_needed(self, feat: FeatureVector):
        if self.ppo_agent is not None:
            return

        obs_dim = int(feat.to_flat_numpy().shape[0])
        self.ppo_agent = PPOAgent(obs_dim=obs_dim)
        if self.model_path is not None and self.model_path.exists():
            self.ppo_agent.load(str(self.model_path))

    def _compute_reward(
        self,
        prev_feat: FeatureVector,
        curr_feat: FeatureVector,
        prev_action: torch.Tensor,
        done: bool,
        stuck: bool,
        timeout: bool,
    ) -> tuple[float, float, float]:
        delta_progress = curr_feat.track_progress - prev_feat.track_progress
        centerline_dist = float(np.linalg.norm(curr_feat.distance_to_centerline))
        speed_norm = float(curr_feat.speed) / 300.0
        steer_value = float(prev_action[0].item())
        gas_value = float(prev_action[1].item())
        throttle = max(0.0, gas_value)
        brake = max(0.0, -gas_value)

        # Keep reward terms on comparable scales to avoid unstable policy updates.
        reward = 500.0 * delta_progress
        reward += -0.25 * max(0.0, centerline_dist - 0.2)
        reward += 0.8 * speed_norm

        # Penalize pressing gas when not making forward progress.
        if curr_feat.speed < self._stuck_speed_threshold and throttle > 0.4:
            reward -= 0.15 * throttle
        if delta_progress < self._stuck_progress_eps and throttle > 0.4:
            reward -= 0.20 * throttle

        # Mildly discourage excessive braking to avoid stop-start behavior.
        reward -= 10 * (brake**2)
        reward -= 0.1 * abs(steer_value)

        movement_vec = np.asarray(curr_feat.position_delta, dtype=float)
        target_vec = np.asarray(curr_feat.to_next_centerline_vec, dtype=float)
        move_norm = float(np.linalg.norm(movement_vec))
        target_norm = float(np.linalg.norm(target_vec))
        alignment_cos = 1.0
        direction_penalty = 0.0
        if move_norm > 1e-6 and target_norm > 1e-6:
            alignment_cos = float(
                np.clip(
                    np.dot(movement_vec, target_vec) / (move_norm * target_norm),
                    -1.0,
                    1.0,
                )
            )
            # 0 when aligned, 1 when orthogonal, 2 when opposite.
            direction_penalty = 0.12 * (1.0 - alignment_cos)
            reward -= direction_penalty

        # if done and self.finished:
        #     reward += 1500.0
        if stuck:
            reward -= 2500.0
        elif timeout:
            reward -= 50.0

        return float(reward), float(direction_penalty), float(alignment_cos)

    def _finalize_pending_transition(
        self,
        curr_feat: FeatureVector,
        done: bool,
        timeout: bool,
        stuck: bool,
    ):
        if self._pending_transition is None:
            return

        prev_feat = self._pending_transition["feat"]
        prev_action = self._pending_transition["action"]
        reward, direction_penalty, alignment_cos = self._compute_reward(
            prev_feat,
            curr_feat,
            prev_action=prev_action,
            done=done,
            timeout=timeout,
            stuck=stuck,
        )
        steer_flip_penalty = float(self._pending_transition["steer_flip_penalty"])
        reward -= steer_flip_penalty

        self._rollout_obs.append(self._pending_transition["obs"])
        self._rollout_actions.append(self._pending_transition["action"])
        self._rollout_log_probs.append(self._pending_transition["log_prob"])
        self._rollout_values.append(self._pending_transition["value"])
        self._rollout_rewards.append(reward)
        self._rollout_dones.append(float(done))
        self._episode_reward += reward

        if self.tb_writer is not None and self.total_steps % self.tb_step_log_interval == 0:
            self.tb_writer.add_scalar("train/reward_step", reward, self.total_steps)
            self.tb_writer.add_scalar(
                "train/track_progress",
                float(curr_feat.track_progress),
                self.total_steps,
            )
            self.tb_writer.add_scalar(
                "train/centerline_distance",
                float(np.linalg.norm(curr_feat.distance_to_centerline)),
                self.total_steps,
            )
            self.tb_writer.add_scalar(
                "train/steer_flip_penalty",
                steer_flip_penalty,
                self.total_steps,
            )
            self.tb_writer.add_scalar(
                "train/steer_flip",
                float(self._pending_transition["steer_flip"]),
                self.total_steps,
            )
            self.tb_writer.add_scalar(
                "train/direction_penalty",
                direction_penalty,
                self.total_steps,
            )
            self.tb_writer.add_scalar(
                "train/movement_target_alignment_cos",
                alignment_cos,
                self.total_steps,
            )

        self._pending_transition = None

    def _train_rollout(self):
        if self.ppo_agent is None or len(self._rollout_rewards) == 0:
            return None

        obs = torch.stack(self._rollout_obs)
        actions = torch.stack(self._rollout_actions)
        old_log_probs = torch.stack(self._rollout_log_probs).view(-1)
        values = torch.stack(self._rollout_values).view(-1)
        rewards = torch.tensor(self._rollout_rewards, dtype=torch.float32)
        dones = torch.tensor(self._rollout_dones, dtype=torch.float32)

        gamma = self.ppo_agent.config.gamma
        lam = self.ppo_agent.config.gae_lambda

        advantages = torch.zeros_like(rewards)
        gae = torch.tensor(0.0)
        next_value = torch.tensor(0.0)

        for t in reversed(range(rewards.shape[0])):
            mask = 1.0 - dones[t]
            delta = rewards[t] + gamma * next_value * mask - values[t]
            gae = delta + gamma * lam * mask * gae
            advantages[t] = gae
            next_value = values[t]

        returns = advantages + values

        return self.ppo_agent.ppo_update(
            obs=obs,
            actions=actions,
            old_log_probs=old_log_probs,
            returns=returns,
            advantages=advantages,
        )

    def _end_episode(self, iface: TMInterface, timeout: bool):
        episode_len = len(self._rollout_rewards)
        metrics = self._train_rollout()
        self.episode_idx += 1

        if metrics is not None:
            print(
                f"Episode {self.episode_idx}: reward={self._episode_reward:.3f}, "
                f"loss={metrics['loss']:.5f}, policy={metrics['policy_loss']:.5f}, "
                f"value={metrics['value_loss']:.5f}, entropy={metrics['entropy']:.5f}"
            )
        else:
            print(f"Episode {self.episode_idx}: no transitions collected")

        if self.tb_writer is not None:
            self.tb_writer.add_scalar(
                "train/episode_reward",
                float(self._episode_reward),
                self.episode_idx,
            )
            self.tb_writer.add_scalar(
                "train/episode_length",
                float(episode_len),
                self.episode_idx,
            )
            if metrics is not None:
                self.tb_writer.add_scalar(
                    "train/loss_total",
                    float(metrics["loss"]),
                    self.episode_idx,
                )
                self.tb_writer.add_scalar(
                    "train/loss_policy",
                    float(metrics["policy_loss"]),
                    self.episode_idx,
                )
                self.tb_writer.add_scalar(
                    "train/loss_value",
                    float(metrics["value_loss"]),
                    self.episode_idx,
                )
                self.tb_writer.add_scalar(
                    "train/entropy",
                    float(metrics["entropy"]),
                    self.episode_idx,
                )
            self.tb_writer.flush()

        if timeout:
            print("Episode terminated by timeout")
        elif self.finished:
            print("Episode finished")

        if (
            self.ppo_agent is not None
            and self.model_path is not None
            and self.episode_idx % self.save_every_episodes == 0
        ):
            self.ppo_agent.save(str(self.model_path))
            print(f"Saved PPO checkpoint to {self.model_path}")

        self._reset_rollout()
        self.on_registered(iface)

    def on_deregistered(self, iface):
        if self.tb_writer is not None:
            self.tb_writer.flush()
            self.tb_writer.close()
        print("Client deregistered")

    def on_registered(self, iface: TMInterface) -> None:
        super().on_registered(iface)
        self._pending_transition = None

    def on_run_step(self, iface: TMInterface, time: int) -> None:
        super().on_run_step(iface, time)

        if time < 0:
            return

        if self.last_feat is None or time < 100:
            iface.set_input_state(
                accelerate=True,
                steer=0,
                sim_clear_buffer=True,
            )
            return

        self._init_agent_if_needed(self.last_feat)

        state = iface.get_simulation_state()
        stuck = False
        if self._pending_transition is not None:
            prev_feat = self._pending_transition["feat"]
            prev_action = self._pending_transition["action"]
            delta_progress = self.last_feat.track_progress - prev_feat.track_progress
            throttle = max(0.0, float(prev_action[1].item()))
            if (
                self.last_feat.speed < self._stuck_speed_threshold
                and delta_progress < self._stuck_progress_eps
            ):
                self._stuck_steps += 1
            else:
                self._stuck_steps = 0

            stuck = self._stuck_steps >= self._max_stuck_steps

        timeout = state.race_time > self.max_episode_time_ms or stuck
        done = self.finished or timeout

        self._finalize_pending_transition(
            curr_feat=self.last_feat,
            done=done,
            timeout=timeout,
            stuck=stuck,
        )

        if done:
            self._end_episode(iface, timeout=timeout)
            if stuck:
                print("Episode terminated by stuck detection")
            return

        (
            input_state,
            obs,
            action,
            log_prob,
            value,
        ) = self.ppo_agent.act_from_feature(
            self.last_feat,
            deterministic=self.deterministic,
            with_grad=False,
        )
        steer_flip_penalty, steer_flip = self._steer_flip_penalty(
            self._prev_action,
            action,
        )

        iface.set_input_state(
            **input_state.to_tm_input(),
            sim_clear_buffer=True,
        )

        self._pending_transition = {
            "obs": obs,
            "action": action,
            "log_prob": log_prob,
            "value": value,
            "feat": self.last_feat,
            "steer_flip_penalty": steer_flip_penalty,
            "steer_flip": steer_flip,
        }
        self._prev_action = action.detach().clone()
        self.total_steps += 1

        if time % 5000 == 0 or done:
            print(
                f"PPO step {self.total_steps}: action={input_state}, "
                f"episode_reward={self._episode_reward:.3f}"
            )
