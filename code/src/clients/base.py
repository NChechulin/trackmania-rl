from tminterface.interface import TMInterface
from tminterface.client import Client


class BaseClient(Client):
    simulation_speed: float = 1.0
    finished: bool = False
    finish_time: int = 0

    def __init__(self, simulation_speed: float = 1.0):
        self.simulation_speed = simulation_speed

    def on_registered(self, iface: TMInterface) -> None:
        # print(f"Registered to {iface.server_name}")
        self.finished = False
        iface.set_speed(self.simulation_speed)
        iface.give_up()

    def on_deregistered(self, iface: TMInterface):
        return
        # print(f"Client {iface.server_name} deregistered")

    def on_checkpoint_count_changed(
        self,
        iface: TMInterface,
        current: int,
        target: int,
    ):
        # print(f"Reached checkpoint {current}/{target}")
        if current == target:
            iface.set_timeout(5000)
            self.finished = True
            iface.prevent_simulation_finish()
            self.on_run_step(iface, iface.get_simulation_state().time)
            self.on_registered(iface)