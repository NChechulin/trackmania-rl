from tminterface.interface import TMInterface
from .base import BaseClient
from pickle import load
import numpy as np

# re-export Road types from the dedicated module
from .road_types import Road, RoadBlock


class RoadClient(BaseClient):
    def __init__(self, simulation_speed: float = 1.0):
        self.simulation_speed = simulation_speed
        self.road = None

        from pygbx import Gbx, GbxType

        g = Gbx(
            r"C:\Program Files (x86)\TmNationsForever\GameData\Tracks\Campaigns\Nations\Green\B02-Race.Challenge.Gbx"
        )
        challenge = g.get_class_by_id(GbxType.CHALLENGE)
        blocks = []

        for block in challenge.blocks:
            if "Sculpt" not in block.name:
                blocks.append(RoadBlock.from_gbx_block(block))
        self.road = Road(blocks)

    def on_registered(self, iface: TMInterface) -> None:
        # print(f"Registered to {iface.server_name}")
        self.finished = False
        iface.set_speed(self.simulation_speed)
        iface.give_up()

    def on_deregistered(self, iface: TMInterface):
        return
        # print(f"Client {iface.server_name} deregistered")

    def on_run_step(self, iface, time):
        super().on_run_step(iface, time)

        state = iface.get_simulation_state()
        pos = state.position
        pos = np.array(pos, dtype=float)

        # calculate the angle of the car relative to the block it's on
        wall_cosine = 0
        distance_to_walls = [0, 0]
        block = self.road.get_current_block(*pos)
        orientation = np.array(state.yaw_pitch_roll, dtype=float)

        if block:
            wall1, wall2 = block.get_wall_vecs()
            car_vec = np.array([np.cos(orientation[0]), 0, np.sin(orientation[0])])
            wall_cosine = max(abs(np.dot(car_vec, wall1)), abs(np.dot(car_vec, wall2)))

            # calculate distances to the walls (the block coordinates are the center of block)
            # the block half-extent along X/Z is 16 units (BLOCK_SIZE / 2)
            half_extent = 16.0
            proj = pos - block.center_xyz
            distance_to_walls = [
                abs(half_extent - np.dot(proj, wall1)),
                abs(half_extent - np.dot(proj, wall2)),
            ]

        if time % 1000 == 0:
            road_block = self.road.get_current_block(*pos)
            print(f"Road block at time {time}: {road_block}")
            print(f"Wall cosine: {wall_cosine:.4f}")
            print(f"Distances to walls: {distance_to_walls}")

    def on_checkpoint_count_changed(
        self,
        iface: TMInterface,
        current: int,
        target: int,
    ):
        # print(f"Reached checkpoint {current}/{target}")
        if current == target:
            self.finished = True
            iface.prevent_simulation_finish()
