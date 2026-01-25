from copy import deepcopy
from dataclasses import field
from pathlib import Path
from time import sleep

from tminterface.interface import TMInterface
from clients.base import BaseClient

from mutator import mutate_action_sequence
from state import ActionSequence, InputState, ReducedGameState
import numpy as np

GAME_TICK = 10


def distance(a, b) -> float:
    return np.linalg.norm(np.array(a), np.array(b))


class GeneticClient(BaseClient):
    action_sequence: ActionSequence
    start_time: int = 0
    best_finish_time: int = 1_000_000
    best_action_sequence: ActionSequence | None = None
    action_sequence_queue: list[ActionSequence] = field(default_factory=list)
    current_iter: int = 0
    MUTATION_RATE = 0.2 / 100
    N_CHILDREN = 10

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

        self.action_sequence_queue = [deepcopy(self.action_sequence)]
        # Initialize best_action_sequence with the initial sequence
        self.best_action_sequence = deepcopy(self.action_sequence)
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
        iface.set_timeout(5000)
        self.current_iter += 1
        self.start_time = 0
        if not self.action_sequence_queue:
            # Use best_action_sequence if available, otherwise fall back to current action_sequence
            base_sequence = (
                self.best_action_sequence
                if self.best_action_sequence is not None
                else self.action_sequence
            )
            self.action_sequence_queue = mutate_action_sequence(
                deepcopy(base_sequence),
                n_sequences=self.N_CHILDREN,
                mutation_rate=self.MUTATION_RATE,
            )
        self.action_sequence = self.action_sequence_queue.pop()

    def on_run_step(self, iface: TMInterface, time: int) -> None:
        # print("Here 0")
        if time < 0:
            return

        if self.action_sequence is None:
            self.on_registered(iface)
            return

        # print("Here 1")
        if self.start_time == 0 or time == 0:
            self.start_time = time
            # print(f"Simulation started! Time: ", time)

        # print("Here 2")

        key = time - self.start_time + GAME_TICK
        if key < 0:
            return
        # print("Here 3")

        if key not in self.action_sequence.actions:
            self.action_sequence = None
            return

        # print("Here 4")

        replay_action = self.action_sequence.actions[key]
        iface.set_input_state(
            **replay_action.to_binary_tm_input(),
            sim_clear_buffer=True,
        )

        # print("Here 5")

        # restart the race on finish
        state = iface.get_simulation_state()

        self.action_sequence.game_states[key] = ReducedGameState(
            key, tuple(state.position), state.display_speed
        )

        if state.race_time > min(self.best_finish_time, 35000):
            print(f"Iteration {self.current_iter} DNF")
            self.action_sequence = None
            self.on_registered(iface)
            return

        if self.finished:
            if state.race_time == self.finish_time:
                print(f"Iteration {self.current_iter} finished in {self.finish_time}")

                if self.finish_time < self.best_finish_time:
                    print(
                        f"Best time updated! {self.best_finish_time} -> {self.finish_time} @ iter {self.current_iter}"
                    )
                    self.best_finish_time = self.finish_time
                    self.best_action_sequence = deepcopy(self.action_sequence)
                    self.action_sequence = None
                    # Strip the sequence to remove all inputs and states after finish time
                    self.best_action_sequence.strip(self.finish_time)
                    path = Path(
                        r"C:\Users\chech\Documents\thesis\code\temp_experiments\best_"
                        + str(self.current_iter)
                        + "_"
                        + str(self.best_finish_time)
                        + ".pkl"
                    )
                    self.best_action_sequence.write_pickle(path)
                    # Generate new generation from the best sequence found
                    # Note: This replaces the current queue, discarding any untested sequences
                    # This implements a (1+1) evolutionary strategy approach
                    self.action_sequence_queue = mutate_action_sequence(
                        deepcopy(self.best_action_sequence),
                        n_sequences=self.N_CHILDREN,
                        mutation_rate=self.MUTATION_RATE,
                        pct_start=max(0.0, 0.95 - self.current_iter / 2000),
                    )

                self.on_registered(iface)
            self.finish_time = state.race_time
