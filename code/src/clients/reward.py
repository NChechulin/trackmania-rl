from dataclasses import dataclass

import numpy as np

from feature import FeatureVector
from state import InputState


@dataclass(slots=True)
class RewardConfig:
    progress_scale: float = 25000.0
    slow_progress_scale: float = 1.0
    regression_penalty_scale: float = 0.5
    speed_scale: float = 0.1
    lateral_error_scale: float = 0.1
    heading_error_scale: float = 1.0
    off_track_deadzone: float = 1.0
    off_track_penalty_scale: float = 0.1
    gas_reward_scale: float = 0.05
    brake_penalty_scale: float = 0.15
    slow_brake_speed_threshold: float = 0.15
    slow_brake_penalty_scale: float = 0.05
    stuck_speed_threshold: float = 0.04
    stuck_progress_threshold: float = 1e-5
    stuck_warmup_steps: int = 100
    stuck_penalty_scale: float = 0.01
    stuck_penalty_cap: float = 0.1
    steer_flip_deadzone: float = 0.15
    steer_flip_penalty: float = 0.1
    off_track_penalty_scale: float = 0.1
    terminal_bonus: float = 10.0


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

        # Penalize driving too far from centerline (beyond deadzone in meters)
        centerline_distance = abs(float(current_feat.lateral_error_norm))
        if centerline_distance > self.config.off_track_deadzone:
            off_track_penalty = (
                centerline_distance - self.config.off_track_deadzone
            ) * self.config.off_track_penalty_scale
            reward -= off_track_penalty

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

        if self._prev_action is not None:
            prev_steer = float(self._prev_action.steer)
            curr_steer = float(action.steer)
            if (
                abs(prev_steer) > self.config.steer_flip_deadzone
                and abs(curr_steer) > self.config.steer_flip_deadzone
                and np.sign(prev_steer) != np.sign(curr_steer)
            ):
                reward -= self.config.steer_flip_penalty

        if done:
            reward += self.config.terminal_bonus

        self._prev_action = action
        # reward is scaled to be roughly in the range of [-1, 1] for typical values, but can exceed this in edge cases
        return float(reward) / 100.0
