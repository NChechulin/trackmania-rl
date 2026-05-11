from dataclasses import dataclass

import numpy as np

from feature import FeatureVector
from state import InputState


@dataclass(slots=True)
class RewardConfig:
    # ============================================================
    # CORE PROGRESS REWARD
    # ============================================================

    # Typical progress_delta ≈ 1e-5
    # Effective reward per good step after /100 ≈ 0.005
    progress_scale: float = 75000.0

    # Penalize being behind expected pace.
    # Reduced substantially to avoid suppressing exploration.
    slow_progress_scale: float = 0.0

    # Penalize moving backward relative to best achieved progress.
    # Reduced heavily to allow recovery and drifting.
    regression_penalty_scale: float = 20.0

    # ============================================================
    # DRIVING QUALITY
    # ============================================================

    # Increased to encourage fast racing instead of merely progressing.
    speed_scale: float = 0.25

    # Slight centerline shaping.
    lateral_error_scale: float = 0.05

    # Reduced to avoid over-constraining racing lines.
    heading_error_scale: float = 0.08

    # ============================================================
    # ACTION SHAPING
    # ============================================================

    # Very small throttle encouragement.
    gas_reward_scale: float = 0.05

    # Braking should generally be discouraged in Trackmania.
    brake_penalty_scale: float = 0.1

    slow_brake_speed_threshold: float = 0.15

    # Extra punishment for braking while nearly stationary.
    slow_brake_penalty_scale: float = 0.04

    # ============================================================
    # STUCK DETECTION
    # ============================================================

    stuck_speed_threshold: float = 0.03

    stuck_progress_threshold: float = 1e-7

    stuck_warmup_steps: int = 200

    stuck_penalty_scale: float = 2.0

    stuck_penalty_cap: float = 5.0

    # ============================================================
    # STEERING SMOOTHNESS
    # ============================================================

    steer_flip_deadzone: float = 0.15
    steer_flip_penalty: float = 0.03

    # ============================================================
    # WALL / TRACK PENALTIES
    # ============================================================

    # Penalize proximity to walls.
    # Centerline = 1.0, wall proximity approaches 0.0
    wall_distance_coef: float = 0.15
    touching_wall_penalty: float = 0.08
    outside_track_penalty: float = 3.5

    # ============================================================
    # TIME PRESSURE
    # ============================================================

    # Tiny dense pressure to finish faster.
    time_penalty_per_step: float = 0.001

    # ============================================================
    # TERMINAL REWARDS
    # ============================================================

    # Reduced heavily so completion does not dominate the reward function.
    terminal_bonus: float = 1200.0

    # Strong enough to encourage fast finishes,
    # but no longer overwhelms the learning signal.
    time_bonus_scale: float = 1200.0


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

        reward = 0.0

        outside_track = (
            current_feat.is_touching_left_wall and current_feat.is_touching_right_wall
        )

        # ========================================================
        # PROGRESS REWARD
        # ========================================================

        reward += self.config.progress_scale * progress_delta * (1 - outside_track)

        current_progress = float(current_feat.track_progress)

        if current_progress > self._best_progress:
            self._best_progress = current_progress
        else:
            regression = self._best_progress - current_progress
            reward -= regression * self.config.regression_penalty_scale

        # ========================================================
        # SLOW PROGRESS PENALTY
        # ========================================================

        expected_progress = np.clip(
            float(current_time_ms) / 45_000.0,
            0.0,
            1.0,
        )

        slow_progress = max(
            0.0,
            expected_progress - current_progress,
        )

        reward -= self.config.slow_progress_scale * slow_progress

        # ========================================================
        # SPEED / DRIVING QUALITY
        # ========================================================

        reward += self.config.speed_scale * float(current_feat.forward_speed_norm)

        reward -= self.config.lateral_error_scale * abs(
            float(current_feat.lateral_error_norm)
        )

        reward -= self.config.heading_error_scale * abs(
            float(current_feat.heading_error_norm)
        )

        # ========================================================
        # WALL DISTANCE SHAPING
        # ========================================================

        min_wall_distance = min(
            float(current_feat.distance_to_left_wall),
            float(current_feat.distance_to_right_wall),
        )

        # Higher penalty near walls.
        reward -= self.config.wall_distance_coef * (0.5 - min_wall_distance)

        # ========================================================
        # ACTION SHAPING
        # ========================================================

        gas = float(action.gas)

        if gas > 0.0:
            is_stuck = (
                float(current_feat.speed_norm) < self.config.stuck_speed_threshold
            )

            reward += gas * self.config.gas_reward_scale * (1.0 - float(is_stuck))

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

        # ========================================================
        # STUCK DETECTION
        # ========================================================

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

        # ========================================================
        # WALL CONTACT
        # ========================================================

        if current_feat.is_touching_left_wall or current_feat.is_touching_right_wall:
            reward -= self.config.touching_wall_penalty

        if outside_track:
            reward -= self.config.outside_track_penalty

        # ========================================================
        # STEERING SMOOTHNESS
        # ========================================================

        if self._prev_action is not None:
            prev_steer = float(self._prev_action.steer)
            curr_steer = float(action.steer)

            if (
                abs(prev_steer) > self.config.steer_flip_deadzone
                and abs(curr_steer) > self.config.steer_flip_deadzone
                and np.sign(prev_steer) != np.sign(curr_steer)
            ):
                reward -= self.config.steer_flip_penalty

        # ========================================================
        # TIME PRESSURE
        # ========================================================

        reward -= self.config.time_penalty_per_step

        # ========================================================
        # TERMINAL BONUS
        # ========================================================

        if done:
            time_efficiency = max(
                0.0,
                1.0 - (current_time_ms / 45_000.0),
            )

            time_based_bonus = time_efficiency * self.config.time_bonus_scale

            reward += self.config.terminal_bonus + time_based_bonus

        self._prev_action = action

        # Final normalization.
        return float(reward / 100.0)
