from dataclasses import dataclass
import numpy as np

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

        match rotation:
            case 0:
                shift = BLOCK_SIZE * np.array([-0.5, 0, -0.5])
            case 1:
                shift = BLOCK_SIZE * np.array([0.5, 0, -0.5])
            case 2:
                shift = BLOCK_SIZE * np.array([0.5, 0, 0.5])
            case 3:
                shift = BLOCK_SIZE * np.array([-0.5, 0, 0.5])

        self.position_xyz = position_grid * BLOCK_SIZE + shift

    @classmethod
    def from_block(cls, block):
        name = block.name
        rotation = block.rotation
        position_grid = np.array([block.position[0], block.position[1], block.position[2]])
        return cls(name, rotation, position_grid)

    def get_wall_vecs(self) -> tuple[Vec3D, Vec3D]:
        # returns two vectors representing the walls of the block, based on its rotation
        if self.rotation % 2 == 0:
            # walls along x-axis
            wall1 = np.array([1, 0, 0])
            wall2 = np.array([-1, 0, 0])

            if self.rotation == 2:
                wall1, wall2 = wall2, wall1
        else:
            # walls along z-axis
            wall1 = np.array([0, 0, -1])
            wall2 = np.array([0, 0, 1])

            if self.rotation == 3:
                wall1, wall2 = wall2, wall1
        return wall1, wall2


@dataclass
class Road:
    blocks: list[RoadBlock]

    def __init__(self, blocks: list[RoadBlock]):
        self.blocks = blocks

    def get_current_block(self, x: float, y: float, z: float) -> Vec3D:
        pos = np.array([x, y, z])
        dists = []
        for block in self.blocks:
            dist = np.linalg.norm(block.position_xyz - pos)
            dists.append((dist, block))
        dists.sort(key=lambda x: x[0])
        return dists[0][1] if dists else None
