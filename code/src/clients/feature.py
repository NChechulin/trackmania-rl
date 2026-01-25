from copy import deepcopy
from dataclasses import asdict
from tminterface.interface import TMInterface
from tminterface.structs import SimStateData
from clients.base import BaseClient
from feature import FeatureVector

import numpy as np


def distance(a, b) -> float:
    return float(np.linalg.norm(b - a))


class FeatureExtractionClient(BaseClient):
    prev_state: SimStateData | None

    def __init__(self, simulation_speed: float = 1.0):
        super().__init__(simulation_speed=simulation_speed)
        self.prev_state = None
        self.total_distance = 0.0

    def on_deregistered(self, iface):
        print("Client deregistered")

    def on_registered(self, iface: TMInterface) -> None:
        super().on_registered(iface)

    def on_run_step(self, iface: TMInterface, time: int) -> None:
        if time < 0:
            return

        state = iface.get_simulation_state()

        curr_pos = np.array(state.position)
        prev_pos = self.prev_state.position if self.prev_state else None

        if prev_pos:
            self.total_distance += distance(curr_pos, prev_pos)

        position_delta = (
            np.array((0.0, 0.0, 0.0)) if prev_pos is None else (curr_pos - prev_pos)
        )

        orientation = np.array(state.yaw_pitch_roll)
        yaw = orientation[0]
        forward_vec = np.array([np.cos(yaw), 0.0, np.sin(yaw)])

        feat = FeatureVector(
            speed=state.display_speed,
            position=curr_pos,
            position_delta=position_delta,
            speed_vec=np.array(state.velocity),
            orientation=orientation,
            forward_vec=forward_vec,
            total_distance=self.total_distance,
        )

        self.prev_state = deepcopy(state)

        if time % 100 == 0:
            print(asdict(feat), sep="\n")
