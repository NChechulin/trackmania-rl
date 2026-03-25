from copy import deepcopy
from dataclasses import asdict
from tminterface.interface import TMInterface
from tminterface.structs import SimStateData
from clients.base import BaseClient
from feature import FeatureVector
from pathlib import Path
import numpy as np
import pandas as pd
from dataclasses import dataclass

import numpy as np


def distance(a, b) -> float:
    return float(np.linalg.norm(b - a))


class FeatureExtractionClient(BaseClient):
    __prev_state: SimStateData | None
    __track_centerline: pd.DataFrame
    last_feat: FeatureVector | None

    def __init__(self, centerline_path: Path, simulation_speed: float = 1.0):
        super().__init__(simulation_speed=simulation_speed)
        self.__track_centerline = pd.read_pickle(centerline_path)
        self.__prev_state = None
        self.distance_travelled = 0.0
        self.speed_ema = 0.0

    def on_deregistered(self, iface):
        print("Client deregistered")

    def on_registered(self, iface: TMInterface) -> None:
        super().on_registered(iface)

    def on_run_step(self, iface: TMInterface, time: int) -> None:
        if time < 0:
            return

        state = iface.get_simulation_state()

        curr_pos = np.array(state.position)
        prev_pos = self.__prev_state.position if self.__prev_state else None

        if prev_pos:
            self.distance_travelled += distance(curr_pos, prev_pos)

        position_delta = (
            np.array((0.0, 0.0, 0.0)) if prev_pos is None else (curr_pos - prev_pos)
        )

        orientation = np.array(state.yaw_pitch_roll)
        yaw = orientation[0]
        forward_vec = np.array([np.cos(yaw), 0.0, np.sin(yaw)])

        self.speed_ema = 0.99 * self.speed_ema + 0.01 * state.display_speed

        # find closest point on track centerline and progress along track
        # centerline positions as (N,3) array
        center_positions = self.__track_centerline[["position_x", "position_y", "position_z"]].to_numpy()
        # compute euclidean distances to each centerline point
        dists = np.linalg.norm(center_positions - curr_pos, axis=1)
        min_idx = int(np.argmin(dists))

        centerline_distance = float(self.__track_centerline.iloc[min_idx]["distance"])
        total_track_length = float(self.__track_centerline.iloc[-1]["distance"])
        track_progress = centerline_distance / total_track_length if total_track_length > 0 else 0.0

        self.last_feat = FeatureVector(
            speed=state.display_speed,
            speed_ema=self.speed_ema,
            position=curr_pos,
            position_delta=position_delta,
            speed_vec=np.array(state.velocity),
            orientation=orientation,
            forward_vec=forward_vec,
            track_progress=track_progress,
            distance_to_centerline=(curr_pos - center_positions[min_idx]),
        )

        self.__prev_state = deepcopy(state)

        if time % 1000 == 0:
            print(self.last_feat)
