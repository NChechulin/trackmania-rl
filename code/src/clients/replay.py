from pathlib import Path

from tminterface.interface import TMInterface
from clients.base import BaseClient
import pandas as pd

from state import InputState


GAME_TICK = 10


class ReplayClient(BaseClient):
    replay: dict[str, list[dict[int, float]]]
    start_time: int = 0

    def __init__(self, recording_path: Path, simulation_speed: float = 1.0) -> None:
        super().__init__(simulation_speed=simulation_speed)
        df = pd.read_csv(
            r"C:\Users\chech\Documents\thesis\code\temp_experiments\example_input.csv"
        ).set_index("time", drop=True)
        self.replay = df.to_dict()
        self.start_time = 0
    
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

        replay_action = InputState(
            steer=self.replay["steer"][key],
            gas=self.replay["gas"][key],
        )
        iface.set_input_state(
            **replay_action.to_binary_tm_input(), sim_clear_buffer=True
        )
