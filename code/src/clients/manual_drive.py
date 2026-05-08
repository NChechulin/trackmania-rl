from tminterface.interface import TMInterface
from clients.feature import FeatureExtractionClient
from clients.reward import TrackRewardCalculator
from feature import FeatureVector
from state import InputState
from feature_visualizer import FeatureVectorVisualizer
import time as systime


class ManualDrive(FeatureExtractionClient):
    def __init__(
        self,
        centerline_path,
        track_path,
        simulation_speed: float = 1.0,
        max_episode_time_ms: int = 45_000,
    ) -> None:
        super().__init__(
            centerline_path=centerline_path,
            track_path=track_path,
            simulation_speed=simulation_speed,
        )
        self.reward_calculator = TrackRewardCalculator()
        self.max_episode_time_ms = max_episode_time_ms

        self._pending_feat = None
        self._episode_return = 0.0
        self._episode_length = 0
        self._episode_start_time = None
        self._total_game_time = 0

        self.feature_visualizer = FeatureVectorVisualizer(width=700, height=900)

    def on_registered(self, iface: TMInterface) -> None:
        super().on_registered(iface)
        self.reward_calculator.reset()
        self._pending_feat = None
        self._episode_return = 0.0
        self._episode_length = 0
        self._episode_start_time = systime.time()

        # Show visualizer window if it has valid features
        if self.last_feat is not None:
            self.feature_visualizer.show(self.last_feat)

    def on_deregistered(self, iface):
        super().on_deregistered(iface)
        self.feature_visualizer.close()

    def on_run_step(self, iface: TMInterface, time: int) -> None:
        super().on_run_step(iface, time)
        if time < 0 or self.last_feat is None:
            return

        state = iface.get_simulation_state()
        current_feat = self.last_feat

        # Update visualization with current feature
        if time % 100 == 0:  # update visualization every 100ms to reduce overhead
            self.feature_visualizer.update(current_feat)

        is_finished = bool(self.finished)
        is_timed_out = bool(
            state.race_time >= self.max_episode_time_ms and not is_finished
        )

        if is_finished:
            print("RACE FINISHED!!!!!!!!!!!!!!!")

        # If we have a previous feature, compute reward from transition
        if self._pending_feat is not None:
            neutral_action = InputState(gas=0.0, steer=0.0)
            reward = self.reward_calculator.calculate(
                previous_feat=self._pending_feat,
                current_feat=current_feat,
                action=neutral_action,
                current_time_ms=state.race_time,
                done=is_finished,
            )
            self._episode_return += reward
            self._episode_length += 1

        # Print episode return every game second
        try:
            if state.race_time % 1000 == 0:
                print(
                    f"Time={state.race_time}ms EpisodeReturn={self._episode_return:.2f}\tFeature={current_feat}"
                )
        except Exception:
            pass

        if is_finished or is_timed_out:
            if is_finished:
                self._total_game_time += state.race_time
            elapsed_real_time = systime.time() - (
                self._episode_start_time or systime.time()
            )
            print(
                f"Manual episode finished: total_game_time={state.race_time}ms, real_time={elapsed_real_time:.2f}s, return={self._episode_return:.2f}, length={self._episode_length}"
            )
            # reset for next episode
            self.on_registered(iface)
            return

        # store current feature for next-step reward calculation
        self._pending_feat = current_feat
