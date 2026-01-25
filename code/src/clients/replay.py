from pathlib import Path

from tminterface.interface import TMInterface
from clients.base import BaseClient

from state import ActionSequence


GAME_TICK = 10


class ReplayClient(BaseClient):
    action_sequence: ActionSequence
    start_time: int = 0

    def __init__(
        self,
        recording_path: Path | None,
        action_sequence: ActionSequence | None,
        simulation_speed: float = 1.0,
    ) -> None:
        super().__init__(simulation_speed=simulation_speed)
        if action_sequence:
            self.action_sequence = action_sequence
        else:
            self.__load_recording(recording_path)

        self.start_time = 0

    def __load_recording(self, recording_path: Path):
        # Try pickle first, fall back to CSV if pickle doesn't exist
        if (
            recording_path.suffix == ".pkl"
            or recording_path.with_suffix(".pkl").exists()
        ):
            self.action_sequence = ActionSequence.from_pickle(
                recording_path.with_suffix(".pkl")
                if recording_path.suffix != ".pkl"
                else recording_path
            )
        else:
            self.action_sequence = ActionSequence.from_csv(recording_path)

    def on_registered(self, iface: TMInterface) -> None:
        super().on_registered(iface)
        self.start_time = 0

    def on_run_step(self, iface: TMInterface, time: int) -> None:
        if time < 0:
            return

        if self.start_time == 0 or time == 0:
            self.start_time = time
            print(f"Simulation started! Time: ", time)

        key = time - self.start_time + GAME_TICK
        if key < 0:
            return

        if key not in self.action_sequence.actions:
            return

        replay_action = self.action_sequence.actions[key]
        iface.set_input_state(
            **replay_action.to_binary_tm_input(),
            sim_clear_buffer=True,
        )
        
        # restart the race on finish
        state = iface.get_simulation_state()
        if self.finished:
            if state.race_time == self.finish_time:
                print("Finished in", self.finish_time)
                self.on_registered(iface)
            self.finish_time = state.race_time
