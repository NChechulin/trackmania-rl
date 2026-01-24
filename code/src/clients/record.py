from pathlib import Path

from tminterface.interface import TMInterface
from clients.base import BaseClient
from state import InputState, StateWriter


class RecordClient(BaseClient):
    writer: StateWriter

    def __init__(self, output_path: Path, simulation_speed: float = 1.0):
        super().__init__(simulation_speed=simulation_speed)
        self.writer = StateWriter(output_path)

    def on_deregistered(self, iface):
        self.writer.flush()
        print("Client deregistered")

    def on_registered(self, iface: TMInterface) -> None:
        super().on_registered(iface)
        self.writer.reset()

    def on_run_step(self, iface: TMInterface, time: int) -> None:
        if time < 0:
            return

        state = iface.get_simulation_state()
        pos = state.position

        user_input = InputState.from_tm_binary_input(
            accelerate=state.input_accelerate,
            brake=state.input_brake,
            left=state.input_left,
            right=state.input_right,
        )
        self.writer.record(time - self.start_time, user_input, tuple(pos))
