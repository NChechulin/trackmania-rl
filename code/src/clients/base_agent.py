from pathlib import Path
import time as systime
from typing import Any
import socket

import torch

from clients.feature import FeatureExtractionClient
from clients.reward import TrackRewardCalculator
from state import InputState
import numpy as np
from typing import List


class BaseAgentClient(FeatureExtractionClient):
    """Common agent client functionality for RL agents.

    Provides episode bookkeeping, reward handling, tensorboard integration
    and hooks for algorithm-specific transition storage and training.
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
        )

        self.deterministic = deterministic
        # remember the initial default provided in __init__ so we can revert
        # between evaluation episodes and normal episodes
        self._deterministic_default = bool(deterministic)
        self.weights_path = Path(weights_path) if weights_path is not None else None
        self.device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        print("using device:", self.device)
        self.max_episode_time_ms = max_episode_time_ms

        # reward / pending transition bookkeeping
        self.reward_calculator = TrackRewardCalculator()
        self._pending_obs: Any | None = None
        self._pending_action: Any | None = None
        self._pending_feat: Any | None = None
        # algorithm-specific pending fields (like log_prob, value) may be set by subclasses
        self._pending_log_prob: Any | None = None
        self._pending_value: Any | None = None

        # episode / script timing
        self._update_count = 0
        self._episode_return = 0.0
        self._episode_length = 0
        self._script_start_time = systime.time()
        self._total_game_time = 0
        self._episode_count = 0
        self.tensorboard_url: str | None = None
        # per-episode / per-step metric buffers
        self._episode_actions: List[np.ndarray] = []
        self._prev_action: np.ndarray | None = None
        self._steering_smoothness = 0.0
        self._throttle_smoothness = 0.0
        self._collision_count = 0
        self._speed_sum = 0.0
        self._speed_count = 0
        self._speed_max = 0.0
        self._lateral_error_sum = 0.0
        self._heading_error_sum = 0.0
        self._track_progress_sum = 0.0
        self._track_progress_count = 0
        self._episode_values: List[float] = []

        # evaluation batch aggregation (keep last N eval episodes)
        self._recent_eval_results: List[dict] = []
        self._eval_aggregation_size = 10
        # system counters
        self._total_env_steps = 0

        # Progress stall detection (applies to all algorithms)
        self._last_progress = -1.0
        self._last_progress_update_time = 0
        self._progress_stall_threshold_ms = (
            3000  # 3 seconds of no progress triggers stall
        )
        self._progress_stall_grace_period_ms = (
            10000  # 10 second grace period before stall detection starts
        )
        self._early_stop_penalty = -50.0  # penalty for early stopping
        self._is_episode_stalled = False  # flag to track if current episode was stalled

        timestamp = systime.strftime("%Y%m%d-%H%M%S")
        self.tb_log_dir = (
            Path(tb_log_dir)
            if tb_log_dir is not None
            else Path.cwd()
            / "runs"
            / "tensorboard"
            / f"{type(self).__name__.lower()}-{timestamp}"
        )

        # TensorBoard writer (optional)
        try:
            from torch.utils.tensorboard import SummaryWriter

            self.writer = SummaryWriter(log_dir=str(self.tb_log_dir))
            self._start_tensorboard(self.tb_log_dir)
        except Exception as e:
            print(f"Failed to initialize TensorBoard SummaryWriter: {e}")
            self.writer = None

    def _start_tensorboard(self, log_dir: Path) -> None:
        """Start a TensorBoard server for the given log directory and print its URL."""
        try:
            from tensorboard import program

            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]

            tb = program.TensorBoard()
            tb.configure(
                argv=[
                    None,
                    "--logdir",
                    str(log_dir),
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                ]
            )
            self.tensorboard_url = tb.launch()
            print(f"TensorBoard started: {self.tensorboard_url}")
        except Exception as e:
            print(f"Failed to start TensorBoard automatically: {e}")

    def on_registered(self, iface) -> None:
        super().on_registered(iface)
        self.reward_calculator.reset()
        self._pending_obs = None
        self._pending_action = None
        self._pending_log_prob = None
        self._pending_value = None
        self._pending_feat = None
        self._episode_return = 0.0
        self._episode_length = 0
        self._script_start_time = systime.time()
        # Toggle deterministic every 10th episode: when starting the next
        # episode, if (completed_episodes + 1) % 10 == 0 run deterministic.
        try:
            upcoming = self._episode_count + 1
            if upcoming % 10 == 0:
                self.deterministic = True
            else:
                self.deterministic = self._deterministic_default
        except Exception:
            # fallback to configured default
            self.deterministic = self._deterministic_default
        # reset per-episode metrics
        self._episode_actions.clear()
        self._prev_action = None
        self._steering_smoothness = 0.0
        self._throttle_smoothness = 0.0
        self._collision_count = 0
        self._speed_sum = 0.0
        self._speed_count = 0
        self._speed_max = 0.0
        self._lateral_error_sum = 0.0
        self._heading_error_sum = 0.0
        self._track_progress_sum = 0.0
        self._track_progress_count = 0
        self._episode_values.clear()
        # Reset progress stall tracking for new episode
        self._last_progress = -1.0
        self._last_progress_update_time = 0
        self._is_episode_stalled = False

    def on_deregistered(self, iface) -> None:
        # Save weights if subclass implements `_save_weights`.
        if self.weights_path is not None and hasattr(self, "_save_weights"):
            try:
                self._save_weights(self.weights_path)
            except Exception:
                pass
        super().on_deregistered(iface)

    def _check_for_progress_stall(
        self, current_progress: float, current_time_ms: int
    ) -> bool:
        """Check if episode should be stopped due to progress stall.

        Returns True if no progress has been made for longer than the stall threshold,
        but only after the grace period expires. This allows the car time to accelerate
        and start moving before checking for stalls.
        """
        # Don't check for stalls during grace period
        if current_time_ms < self._progress_stall_grace_period_ms:
            if current_progress > self._last_progress + 1e-7:
                # Still updating progress during grace period
                self._last_progress = current_progress
                self._last_progress_update_time = current_time_ms
            return False

        if current_progress > self._last_progress + 1e-7:
            # Progress improved, update tracking
            self._last_progress = current_progress
            self._last_progress_update_time = current_time_ms
            return False

        # Progress stalled, check if threshold exceeded
        time_since_progress = current_time_ms - self._last_progress_update_time
        if time_since_progress > self._progress_stall_threshold_ms:
            return True

        return False

    def on_run_step(self, iface, time: int) -> None:
        """Collect per-step metrics from the latest feature vector.

        This method is invoked by subclasses via `super().on_run_step(...)`.
        It collects speed, errors, collisions and action deltas used for
        episode-level metrics and policy statistics.
        """
        # Let FeatureExtractionClient update `self.last_feat` and internal state
        super().on_run_step(iface, time)

        if time < 0 or self.last_feat is None:
            return

        feat = self.last_feat

        # driving behaviour metrics
        try:
            speed = float(feat.speed_norm)
            self._speed_sum += speed
            self._speed_count += 1
            if speed > self._speed_max:
                self._speed_max = speed
        except Exception:
            pass

        try:
            self._lateral_error_sum += float(feat.lateral_error_norm)
            self._heading_error_sum += float(feat.heading_error_norm)
        except Exception:
            pass

        try:
            self._track_progress_sum += float(feat.track_progress)
            self._track_progress_count += 1
        except Exception:
            pass

        # collisions / wall contacts
        try:
            if getattr(feat, "is_touching_left_wall", False):
                self._collision_count += 1
            if getattr(feat, "is_touching_right_wall", False):
                self._collision_count += 1
        except Exception:
            pass

        # action statistics (we observe the action that was pending from previous step)
        if self._pending_action is not None:
            try:
                a = np.asarray(self._pending_action, dtype=np.float32)
                self._episode_actions.append(a)
                if self._prev_action is not None:
                    delta = a - self._prev_action
                    # gas at index 0, steer at index 1
                    self._throttle_smoothness += abs(float(delta[0]))
                    self._steering_smoothness += abs(float(delta[1]))
                self._prev_action = a
            except Exception:
                pass

    def _process_pending_transition(
        self, state, current_feat, current_obs, is_finished: bool, is_timed_out: bool
    ):
        """Compute reward for a pending transition and delegate storage to subclass.

        Subclasses should implement `_store_transition(...)` to persist transitions
        in the algorithm-specific way (replay buffer, rollout buffer, etc.).
        """
        if (
            self._pending_obs is None
            or self._pending_action is None
            or self._pending_feat is None
        ):
            return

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

        # record value estimate for stability metrics if present
        try:
            if self._pending_value is not None:
                self._episode_values.append(float(self._pending_value))
        except Exception:
            pass

        # count environment steps for system metrics
        try:
            self._total_env_steps += 1
        except Exception:
            pass

        # Delegate storage to subclass
        if hasattr(self, "_store_transition"):
            try:
                self._store_transition(
                    obs=self._pending_obs,
                    action=self._pending_action,
                    log_prob=self._pending_log_prob,
                    reward=reward,
                    done=(is_finished or is_timed_out),
                    value=self._pending_value,
                    next_obs=current_obs,
                )
            except Exception:
                pass

    def _apply_early_stop_penalty(self) -> None:
        """Apply penalty for early episode stop due to progress stall."""
        self._is_episode_stalled = True
        self._episode_return += self._early_stop_penalty

    def _handle_episode_end(
        self, state, finished: bool, timed_out: bool, stalled: bool = False
    ) -> None:
        """Handle end of episode, optionally marking it as stalled.

        Args:
            state: Simulation state
            finished: Whether episode finished normally
            timed_out: Whether episode hit timeout
            stalled: Whether episode was stopped due to progress stall
        """
        if stalled:
            self._is_episode_stalled = True

        # allow subclass to run any final training
        if hasattr(self, "_maybe_train_force"):
            try:
                self._maybe_train_force(force=True)
            except Exception as e:
                print(f"Error in _maybe_train_force: {e}")
                import traceback

                traceback.print_exc()
        elif hasattr(self, "_maybe_train"):
            try:
                self._maybe_train(force=True)
            except Exception as e:
                print(f"Error in _maybe_train: {e}")
                import traceback

                traceback.print_exc()

        if finished:
            self._total_game_time += state.race_time

        # allow subclass to print or collect more info
        if hasattr(self, "_on_episode_end"):
            try:
                self._on_episode_end(finished=finished, timed_out=timed_out)
            except Exception:
                pass

        # accumulate evaluation batch results when running deterministic evals
        try:
            if self.deterministic:
                res = {
                    "lap_time": int(state.race_time) if finished else None,
                    "reward": float(self._episode_return),
                    "finished": bool(finished),
                    "track_progress": (
                        float(self.last_feat.track_progress)
                        if self.last_feat is not None
                        else 0.0
                    ),
                }
                self._recent_eval_results.append(res)
                # keep only last N eval episodes
                if len(self._recent_eval_results) > self._eval_aggregation_size:
                    self._recent_eval_results.pop(0)
        except Exception:
            pass

        # publish metrics to tensorboard if available
        self._publish_episode_metrics(state=state)

        # reset episode state
        if state.time > 0 and self._episode_length > 0:
            self._episode_count += 1

    def _publish_episode_metrics(self, state=None) -> None:
        """Publish collected episode metrics to TensorBoard.

        If `self.deterministic` is True, metrics are logged under `eval/`.
        Otherwise they are logged under `train/`. Some episode-level
        metrics are always published under `episode/` and `system/`.
        """
        if self.writer is None:
            return

        step = self._episode_count
        mean_step_reward = (
            self._episode_return / max(1, self._episode_length)
            if self._episode_length > 0
            else 0.0
        )

        # basic episode metrics (always)
        self.writer.add_scalar("episode/return", float(self._episode_return), step)
        self.writer.add_scalar(
            "episode/mean_step_reward", float(mean_step_reward), step
        )
        self.writer.add_scalar("episode/length", int(self._episode_length), step)
        self.writer.add_scalar(
            "episode/total_game_time_ms", int(self._total_game_time), step
        )

        elapsed_real_time = systime.time() - self._script_start_time
        self.writer.add_scalar(
            "episode/elapsed_real_time_s", float(elapsed_real_time), step
        )

        # system metrics
        try:
            self.writer.add_scalar(
                "system/elapsed_hours", float(elapsed_real_time / 3600.0), step
            )
            self.writer.add_scalar(
                "system/total_env_steps", int(self._total_env_steps), step
            )
        except Exception:
            pass

        # choose namespace based on deterministic flag
        ns = "eval" if self.deterministic else "train"

        # driving quality metrics
        try:
            if self._speed_count > 0:
                mean_speed = float(self._speed_sum / max(1, self._speed_count))
                self.writer.add_scalar(f"{ns}/mean_speed", mean_speed, step)
                self.writer.add_scalar(f"{ns}/max_speed", float(self._speed_max), step)
        except Exception:
            pass

        try:
            lateral_mean = (
                float(self._lateral_error_sum / max(1, self._speed_count))
                if self._speed_count > 0
                else 0.0
            )
            heading_mean = (
                float(self._heading_error_sum / max(1, self._speed_count))
                if self._speed_count > 0
                else 0.0
            )
            self.writer.add_scalar(f"{ns}/lateral_error_mean", lateral_mean, step)
            self.writer.add_scalar(f"{ns}/heading_error_mean", heading_mean, step)
        except Exception:
            pass

        # collision metrics
        try:
            self.writer.add_scalar(
                f"{ns}/collision_count", int(self._collision_count), step
            )
            # also expose under train/ always for convenience
            if ns == "eval":
                self.writer.add_scalar(
                    "train/collision_count", int(self._collision_count), step
                )
        except Exception:
            pass

        # policy/action statistics
        try:
            if len(self._episode_actions) > 0:
                arr = np.asarray(self._episode_actions, dtype=np.float32)
                gas = arr[:, 0]
                steer = arr[:, 1]
                self.writer.add_scalar(f"policy/gas_mean", float(gas.mean()), step)
                self.writer.add_scalar(f"policy/gas_std", float(gas.std()), step)
                self.writer.add_scalar(
                    f"policy/steering_mean", float(steer.mean()), step
                )
                self.writer.add_scalar(f"policy/steering_std", float(steer.std()), step)
                self.writer.add_scalar(
                    f"policy/gas_abs_mean", float(np.mean(np.abs(gas))), step
                )
                self.writer.add_scalar(
                    f"policy/steering_abs_mean", float(np.mean(np.abs(steer))), step
                )
        except Exception:
            pass

        # smoothness metrics
        try:
            self.writer.add_scalar(
                f"{ns}/steering_smoothness", float(self._steering_smoothness), step
            )
            self.writer.add_scalar(
                f"{ns}/throttle_smoothness", float(self._throttle_smoothness), step
            )
        except Exception:
            pass

        # training stability / value stats
        try:
            if len(self._episode_values) > 0:
                vals = np.asarray(self._episode_values, dtype=np.float32)
                self.writer.add_scalar(f"train/value_mean", float(vals.mean()), step)
                self.writer.add_scalar(f"train/value_std", float(vals.std()), step)
        except Exception:
            pass

        # evaluation batch aggregations (recent deterministic episodes)
        try:
            if self.deterministic and len(self._recent_eval_results) > 0:
                # compute aggregated stats across the recent eval episodes
                lap_times = [
                    r["lap_time"]
                    for r in self._recent_eval_results
                    if r["lap_time"] is not None
                ]
                rewards = [r["reward"] for r in self._recent_eval_results]
                finishes = [
                    1 if r["finished"] else 0 for r in self._recent_eval_results
                ]
                progresses = [
                    r.get("track_progress", 0.0) for r in self._recent_eval_results
                ]

                if len(lap_times) > 0:
                    self.writer.add_scalar(
                        "eval/best_lap_time", float(min(lap_times)), step
                    )
                    self.writer.add_scalar(
                        "eval/mean_lap_time", float(np.mean(lap_times)), step
                    )
                    self.writer.add_scalar(
                        "eval/median_lap_time", float(np.median(lap_times)), step
                    )
                self.writer.add_scalar(
                    "eval/completion_rate", float(np.mean(finishes)), step
                )
                self.writer.add_scalar(
                    "eval/mean_reward", float(np.mean(rewards)), step
                )
                self.writer.add_scalar("eval/max_reward", float(np.max(rewards)), step)
                if len(lap_times) > 0:
                    self.writer.add_scalar(
                        "eval/time_to_finish", float(np.mean(lap_times)), step
                    )
                self.writer.add_scalar(
                    "eval/checkpoints_reached_mean", float(np.mean(progresses)), step
                )
                self.writer.add_scalar(
                    "eval/track_progress_mean", float(np.mean(progresses)), step
                )
        except Exception:
            pass

        self.writer.flush()

    def publish_nn_metrics(
        self, metrics: dict[str, float], step: int | None = None
    ) -> None:
        """Publish neural-network specific metrics (like clipfrac) to tensorboard.

        Metrics keys will be prefixed with `nn/` in tensorboard.
        """
        if self.writer is None:
            return
        for k, v in metrics.items():
            try:
                tag = f"nn/{k}"
                if step is None:
                    # use internal update counter as fallback
                    self.writer.add_scalar(tag, float(v), self._update_count)
                else:
                    self.writer.add_scalar(tag, float(v), step)
            except Exception:
                pass
        self.writer.flush()

    def on_checkpoint_count_changed(self, iface, current, target):
        self._handle_episode_end(
            state=iface.get_simulation_state(),
            finished=(current == target),
            timed_out=False,
        )
        super().on_checkpoint_count_changed(iface, current, target)
