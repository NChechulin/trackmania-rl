from pathlib import Path
from time import sleep
from tminterface.interface import TMInterface
from tminterface.client import Client, run_client
import numpy as np
import sys
import pandas as pd

from state import InputState, StateWriter
from utils import RandomActionGenerator

SAMPLING_INTERVAL_MS = 10
POS_EPS = 1e-6


def distance(a, b):
    return np.linalg.norm(np.asarray(a) - np.asarray(b))


class MainClient(Client):
    def __init__(self) -> None:
        super().__init__()
        self.last_position = None
        self.cum_distance = 0.0
        self.last_step = 0
        self.action_generator = RandomActionGenerator(
            alpha=0.995, steer_bias=0.00, acceleration_bias=0.2
        )
        self.writer = StateWriter(
            Path(
                r"C:\Users\chech\Documents\thesis\code\temp_experiments\user_input.csv"
            )
        )
        self.start_time = 0

        df = pd.read_csv(
            r"C:\Users\chech\Documents\thesis\code\temp_experiments\example_input.csv"
        ).set_index("time", drop=True)
        self.replay = df.to_dict()

    def on_registered(self, iface: TMInterface) -> None:
        print(f"Registered to {iface.server_name}")
        iface.respawn()
        iface.set_speed(5)
        self.start_time = 0
        self.writer.reset()

    def on_deregistered(self, iface):
        self.writer.flush()
        print("Client deregistered")

    def on_run_step(self, iface: TMInterface, time: int) -> None:
        if time < 0:
            return
        if time % SAMPLING_INTERVAL_MS != 0:
            print("VSE PIZDEEEEC")
            exit()

        if self.start_time == 0 or time == 0:
            print("Simulation running! Start time:", time)
            self.start_time = time

        self.last_step = time
        state = iface.get_simulation_state()
        pos = state.position
        if self.last_position:
            self.cum_distance += distance(self.last_position, pos)
        self.last_position = pos

        # user_input = InputState.from_tm_binary_input(accelerate=state.input_accelerate, brake=state.input_brake, left=state.input_left, right=state.input_right)
        # self.writer.record(time - self.start_time, user_input, tuple(pos))

        #         print(
        #             f"""
        # time={time}
        # cum_dist={self.cum_distance}
        # velocity={state.velocity}
        #               """
        #         )

        # random_action = self.action_generator.generate()
        # print(f"Random action: {random_action}")
        # iface.set_input_state(**random_action.to_tm_input())

        key = time - self.start_time + SAMPLING_INTERVAL_MS
        if key < 0:
            return
        replay_pos = (
            self.replay["x"][key],
            self.replay["y"][key],
            self.replay["z"][key],
        )
        # print(replay_pos)
        print(
            f"tick: {time - self.start_time}, pos={tuple(pos)}, replay_pos={replay_pos}, dist={distance(pos, replay_pos)}"
        )
        replay_action = InputState(
            steer=self.replay["steer"][key],
            gas=self.replay["gas"][key],
        )
        # print(f"Sending event {replay_action.to_binary_tm_input()} instead of {replay_action}")
        iface.set_input_state(
            **replay_action.to_binary_tm_input(), sim_clear_buffer=True
        )

    def on_checkpoint_count_changed(
        self, iface: TMInterface, current: int, target: int
    ):
        print(f"Reached checkpoint {current}/{target}")
        if current == target:
            self.finished = True
            iface.prevent_simulation_finish()


def main():
    server_name = f"TMInterface{sys.argv[1]}" if len(sys.argv) > 1 else "TMInterface0"
    print(f"Connecting to {server_name}...")
    run_client(MainClient(), server_name)


if __name__ == "__main__":
    main()
