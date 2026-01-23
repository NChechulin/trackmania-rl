from tminterface.interface import TMInterface
from tminterface.client import Client, run_client
import numpy as np
import sys

from utils import RandomActionGenerator

SAMPLING_INTERVAL_MS = 25
POS_EPS = 1e-6


def distance(a, b):
    if a is None or b is None:
        return 0
    d = np.abs(np.array(a) - np.array(b))
    return np.linalg.norm(np.minimum(d, POS_EPS))


class MainClient(Client):
    def __init__(self) -> None:
        super().__init__()
        self.last_position = None
        self.cum_distance = 0.0
        self.last_step = 0
        self.action_generator = RandomActionGenerator(alpha=0.995, steer_bias=0.00, acceleration_bias=0.2)

    def on_registered(self, iface: TMInterface) -> None:
        print(f"Registered to {iface.server_name}")

    def on_run_step(self, iface: TMInterface, time: int) -> None:
        if time < 0 or (time - self.last_step) < SAMPLING_INTERVAL_MS:
            return

        self.last_step = time
        state = iface.get_simulation_state()
        pos = state.position
        self.cum_distance += distance(self.last_position, pos)
        self.last_position = pos

        print(
            f"""
time={time}
cum_dist={self.cum_distance}
velocity={state.velocity}
              """
        )

        random_action = self.action_generator.generate()
        print(f"Random action: {random_action}")
        iface.set_input_state(**random_action.to_tm_input())
        print(f"TM input: {iface.get_input_state()}")


def main():
    server_name = f"TMInterface{sys.argv[1]}" if len(sys.argv) > 1 else "TMInterface0"
    print(f"Connecting to {server_name}...")
    run_client(MainClient(), server_name)


if __name__ == "__main__":
    main()
