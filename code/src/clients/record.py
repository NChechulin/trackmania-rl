from pathlib import Path

from tminterface.interface import TMInterface
from clients.base import BaseClient
from state import InputState, ActionSequence, ReducedGameState


class RecordClient(BaseClient):
    action_sequence: ActionSequence
    output_path: Path

    def __init__(self, output_path: Path, simulation_speed: float = 1.0):
        super().__init__(simulation_speed=simulation_speed)
        self.output_path = output_path
        self.action_sequence = ActionSequence(actions={}, game_states={})

    def on_deregistered(self, iface):
        self.action_sequence.write_pickle(self.output_path)
        print("Client deregistered")

    def on_registered(self, iface: TMInterface) -> None:
        super().on_registered(iface)
        self.action_sequence = ActionSequence(actions={}, game_states={})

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
        
        relative_time = time
        game_state = ReducedGameState(
            time=relative_time,
            position=tuple(pos),
            velocity=state.velocity,
        )
        self.action_sequence.append(relative_time, user_input, game_state)
