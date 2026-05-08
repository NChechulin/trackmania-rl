from pathlib import Path
import time as systime
from typing import Any
import socket

import torch

from clients.feature import FeatureExtractionClient
from clients.reward import TrackRewardCalculator
from state import InputState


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

    def on_deregistered(self, iface) -> None:
        # Save weights if subclass implements `_save_weights`.
        if self.weights_path is not None and hasattr(self, "_save_weights"):
            try:
                self._save_weights(self.weights_path)
            except Exception:
                pass
        super().on_deregistered(iface)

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

    def _handle_episode_end(self, state, finished: bool, timed_out: bool) -> None:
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

        # publish metrics to tensorboard if available
        self._publish_episode_metrics()

        # reset episode state
        if state.time > 0 and self._episode_length > 0:
            self._episode_count += 1

    def _publish_episode_metrics(self) -> None:
        if self.writer is None:
            return
        step = self._episode_count
        mean_step_reward = (
            self._episode_return / max(1, self._episode_length)
            if self._episode_length > 0
            else 0.0
        )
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
