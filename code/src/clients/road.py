from tminterface.interface import TMInterface
from .base import BaseClient
from pickle import load
import numpy as np

from dataclasses import dataclass

Vec3D = np.ndarray

BLOCK_SIZE = np.array([32, 8, 32])


@dataclass
class RoadBlock:
    name: str
    rotation: int
    position_grid: Vec3D
    position_xyz: Vec3D

    def __init__(self, name: str, rotation: int, position_grid: Vec3D):
        self.name = name
        self.rotation = rotation
        self.position_grid = position_grid
        self.position_xyz = position_grid * BLOCK_SIZE + np.array(
            [16, 0, 16]
        )  # get center of block

    @classmethod
    def from_block(cls, block):
        name = block.name
        rotation = block.rotation
        position_grid = np.array(
            [block.position[0], block.position[1], block.position[2]]
        )
        return cls(name, rotation, position_grid)

    def get_wall_vecs(self) -> tuple[Vec3D, Vec3D]:
        # returns two vectors representing the walls of the block, based on its rotation
        if self.rotation % 2 == 0:
            # walls along x-axis
            wall1 = np.array([1, 0, 0])
            wall2 = np.array([-1, 0, 0])
        else:
            # walls along z-axis
            wall1 = np.array([0, 0, 1])
            wall2 = np.array([0, 0, -1])
        return wall1, wall2


@dataclass
class Road:
    blocks: list[RoadBlock]

    def __init__(self, blocks: list[RoadBlock]):
        self.blocks = blocks

    def get_current_block(self, x: float, _y: float, z: float) -> Vec3D:
        pos = np.array([x, 0, z])
        dists = []
        for block in self.blocks:
            blockpos = block.position_xyz
            blockpos[1] = 0

            dist = np.linalg.norm(blockpos - pos)
            dists.append((dist, block))
        dists.sort(key=lambda x: x[0])
        return dists[0][1] if dists else None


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
                blocks.append(RoadBlock.from_block(block))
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
            proj = pos - block.position_xyz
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
