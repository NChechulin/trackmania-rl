from dataclasses import dataclass

import numpy as np

from feature import FeatureVector
from state import InputState


@dataclass(slots=True)
class RewardConfig:
    progress_scale: float = 50000.0  # typical delta_progress value is ~1e-5
    slow_progress_scale: float = (
        0.8  # how much to penalize progress that is slower than expected based on time (expected progress is current_time_ms / 45_000)
    )
    regression_penalty_scale: float = (
        250.0  # how much to penalize progress regression compared to best progress achieved in the episode
    )
    speed_scale: float = 0.08  # how much to reward forward speed (in normalized units)
    lateral_error_scale: float = (
        0.2  # how much to penalize lateral offset from centerline (in normalized units)
    )
    heading_error_scale: float = (
        0.5  # how much to penalize heading error compared to track direction (in normalized units)
    )

    gas_reward_scale: float = (
        0.08  # how much to reward pressing the gas (in normalized units)
    )
    brake_penalty_scale: float = (
        0.12  # how much to penalize pressing the brake (in normalized units)
    )
    slow_brake_speed_threshold: float = (
        0.15  # speed (in normalized units) below which braking starts to incur an additional penalty
    )
    slow_brake_penalty_scale: float = (
        0.04  # additional penalty scale for braking at very low speeds, scaled by how close the speed is to zero (in normalized units)
    )
    stuck_speed_threshold: float = (
        0.04  # speed below which the car is considered potentially stuck (in normalized units)
    )
    stuck_progress_threshold: float = (
        1e-7  # progress change below which the car is considered potentially stuck (in normalized units)
    )
    stuck_warmup_steps: int = (
        100  # number of consecutive steps below the stuck thresholds before applying a penalty
    )
    stuck_penalty_scale: float = (
        0.8  # how much to penalize being stuck (in normalized units), scaled by the number of consecutive stuck steps beyond the warmup
    )
    stuck_penalty_cap: float = (
        1.0  # maximum penalty for being stuck (in normalized units)
    )
    steer_flip_deadzone: float = (
        0.15  # minimum absolute steer value to consider for steer flip penalty (in normalized units)
    )
    steer_flip_penalty: float = (
        0.05  # penalty for flipping steer direction abruptly (in normalized units)
    )
    off_track_penalty_scale: float = (
        0.9  # how much to penalize being off-track, based on distance to walls (in normalized units)
    )
    terminal_bonus: float = (
        500.0  # bonus for completing the track (in normalized units)
    )
    touching_wall_penalty: float = (
        0.2  # penalty for touching either wall (in normalized units)
    )
    outside_track_penalty: float = (
        2.0  # penalty for being outside the track (in normalized units), determined by both left and right wall distances being very small (indicating likely off-track or in grass)
    )
    time_penalty_per_step: float = (
        0.001  # penalty per step to discourage unnecessary steps and encourage finishing quickly (in normalized units)
    )
    time_bonus_scale: float = (
        2500  # scales the terminal bonus based on completion time efficiency (in normalized units)
    )


class TrackRewardCalculator:
    def __init__(self, config: RewardConfig | None = None):
        self.config = config or RewardConfig()
        self.reset()

    def reset(self) -> None:
        self._stuck_steps = 0
        self._prev_action: InputState | None = None
        self._best_progress = 0.0

    def calculate(
        self,
        previous_feat: FeatureVector,
        current_feat: FeatureVector,
        action: InputState,
        current_time_ms: int,
        done: bool = False,
    ) -> float:
        progress_delta = float(current_feat.progress_delta)
        if not np.isfinite(progress_delta):
            progress_delta = float(
                current_feat.track_progress - previous_feat.track_progress
            )

        reward = self.config.progress_scale * progress_delta

        # Track best progress and penalize regression
        current_progress = float(current_feat.track_progress)
        if current_progress > self._best_progress:
            self._best_progress = current_progress
        else:
            regression = self._best_progress - current_progress
            reward -= regression * self.config.regression_penalty_scale

        expected_progress = min(max(float(current_time_ms) / 45_000.0, 0.0), 1.0)
        slow_progress = max(0.0, expected_progress - current_progress)
        reward -= self.config.slow_progress_scale * slow_progress

        reward += self.config.speed_scale * float(current_feat.forward_speed_norm)
        reward -= self.config.lateral_error_scale * abs(
            float(current_feat.lateral_error_norm)
        )
        reward -= self.config.heading_error_scale * abs(
            float(current_feat.heading_error_norm)
        )

        reward -= self.config.off_track_penalty_scale * abs(
            min(current_feat.distance_to_left_wall, current_feat.distance_to_right_wall)
            - 0.5
        )

        # Reward for pressing gas, penalty for braking
        gas = float(action.gas)
        if gas > 0.0:
            reward += gas * self.config.gas_reward_scale
        elif gas < 0.0:
            brake_amount = abs(gas)
            reward -= brake_amount * self.config.brake_penalty_scale

            speed_norm = float(current_feat.speed_norm)
            if speed_norm < self.config.slow_brake_speed_threshold:
                slow_brake_factor = 1.0 - (
                    speed_norm / self.config.slow_brake_speed_threshold
                )
                reward -= (
                    brake_amount
                    * slow_brake_factor
                    * self.config.slow_brake_penalty_scale
                )

        if (
            float(current_feat.speed_norm) < self.config.stuck_speed_threshold
            and abs(progress_delta) < self.config.stuck_progress_threshold
        ):
            self._stuck_steps += 1
        else:
            self._stuck_steps = 0

        if self._stuck_steps >= self.config.stuck_warmup_steps:
            stuck_penalty = min(
                self.config.stuck_penalty_cap,
                self.config.stuck_penalty_scale
                * float(self._stuck_steps - self.config.stuck_warmup_steps + 1),
            )
            reward -= stuck_penalty

        if current_feat.is_touching_left_wall or current_feat.is_touching_right_wall:
            reward -= self.config.touching_wall_penalty

        # off-track penalty if both left and right wall distances are very small (indicating likely off-track or in grass)
        if (
            current_feat.distance_to_left_wall < 1e-2
            and current_feat.distance_to_right_wall < 1e-2
        ):
            reward -= self.config.outside_track_penalty

        if self._prev_action is not None:
            prev_steer = float(self._prev_action.steer)
            curr_steer = float(action.steer)
            if (
                abs(prev_steer) > self.config.steer_flip_deadzone
                and abs(curr_steer) > self.config.steer_flip_deadzone
                and np.sign(prev_steer) != np.sign(curr_steer)
            ):
                reward -= self.config.steer_flip_penalty

        # Per-step time penalty to discourage unnecessary steps
        reward -= self.config.time_penalty_per_step

        if done:
            # Terminal bonus + time-based bonus (faster completion = larger bonus)
            time_efficiency = 1.0 - (current_time_ms / 45_000.0)
            time_efficiency = max(0.0, time_efficiency)  # clamp to [0, 1]
            time_based_bonus = time_efficiency * self.config.time_bonus_scale
            reward += self.config.terminal_bonus + time_based_bonus

        self._prev_action = action
        return float(np.clip(float(reward) / 100.0, -1, 1e9))
