from dataclasses import dataclass
import numpy as np
from enum import Enum
from copy import deepcopy

Vec3D = np.ndarray

BLOCK_SIZE = (
    32.0  # each block is 32x32 in TM, we can scale it down for easier calculations
)
BLOCK_DIMENSIONS = np.array([32, 8, 32])
_WALL_DISTANCE_SCALE = 23.0


class EnterDirection(Enum):
    ZPLUS = 0
    XMINUS = 1
    ZMINUS = 2
    XPLUS = 3

    def __repr__(self):
        return f"EnterDirection.{self.name}"


@dataclass
class RoadBlock:
    name: str
    rotation: int
    position_grid: Vec3D
    center_xyz: Vec3D
    dimensions: Vec3D
    enter_direction: EnterDirection | None

    def __init__(
        self,
        name: str,
        rotation: int,
        position_grid: Vec3D,
    ):
        self.name = name
        self.rotation = rotation
        self.position_grid = position_grid
        self.enter_direction = None

        match name:
            case "StadiumRoadMainGTCurve2":
                self.dimensions = BLOCK_DIMENSIONS * np.array([2, 1, 2])
            case "StadiumRoadMain":
                self.dimensions = BLOCK_DIMENSIONS
            case "StadiumRoadMainStartLine":
                self.dimensions = BLOCK_DIMENSIONS
            case _:
                self.dimensions = BLOCK_DIMENSIONS

        shift = self.dimensions * np.array([0.5, 0, 0.5])
        self.center_xyz = position_grid * BLOCK_DIMENSIONS + shift

        # Compute 4 corners of the block footprint
        half_size = self.dimensions / 2
        min_corner = self.center_xyz - half_size
        max_corner = self.center_xyz + half_size

        self._top_left_corner = np.array([min_corner[0], min_corner[1], min_corner[2]])
        self._top_right_corner = np.array([max_corner[0], min_corner[1], min_corner[2]])
        self._bottom_left_corner = np.array(
            [min_corner[0], min_corner[1], max_corner[2]]
        )
        self._bottom_right_corner = np.array(
            [max_corner[0], min_corner[1], max_corner[2]]
        )

    def update_enter_direction(self, prev_block: "RoadBlock" = None) -> None:
        self.enter_direction = None

        if self.name == "StadiumRoadMainStartLine":
            self.enter_direction = EnterDirection(self.rotation)
            return

        if prev_block is None:
            return

        # Determine the entry direction from the delta between consecutive block centers.
        # When a previous block spans multiple tiles, use the dominant axis.
        delta = self.center_xyz - prev_block.center_xyz

        if abs(delta[0]) > abs(delta[2]):
            self.enter_direction = (
                EnterDirection.XPLUS if delta[0] > 0 else EnterDirection.XMINUS
            )
        else:
            self.enter_direction = (
                EnterDirection.ZPLUS if delta[2] > 0 else EnterDirection.ZMINUS
            )

    @classmethod
    def from_gbx_block(cls, block):
        name = block.name
        rotation = block.rotation
        position_grid = np.array(
            [block.position[0], block.position[1], block.position[2]]
        )
        return cls(name, rotation, position_grid)

    def top_left_corner(self) -> Vec3D:
        return self._top_left_corner.copy()

    def top_right_corner(self) -> Vec3D:
        return self._top_right_corner.copy()

    def bottom_left_corner(self) -> Vec3D:
        return self._bottom_left_corner.copy()

    def bottom_right_corner(self) -> Vec3D:
        return self._bottom_right_corner.copy()

    def get_lateral_distance_to_walls(
        self, x: float, y: float, z: float
    ) -> tuple[float, float]:
        pos = np.array([x, y, z])

        left_wall_dist = 16.0
        right_wall_dist = 16.0

        if self.name == "StadiumRoadMainGTCurve2":
            # 2x2 curved block with a turn
            # inner radius is 16, outer radius is 32

            corner = None

            match self.rotation:
                case 0:
                    corner = self.bottom_left_corner()
                case 1:
                    corner = self.top_left_corner()
                case 2:
                    corner = self.top_right_corner()
                case 3:
                    corner = self.bottom_right_corner()

            corner[1] = pos[1]  # set y to car's y for distance calculation
            distance_to_corner = np.linalg.norm(pos - corner)
            left_wall_dist = abs(distance_to_corner - BLOCK_SIZE)
            right_wall_dist = abs(BLOCK_SIZE - left_wall_dist)

            if self.rotation == 0 and self.enter_direction == EnterDirection.XPLUS:
                left_wall_dist, right_wall_dist = right_wall_dist, left_wall_dist
            elif self.rotation == 2 and self.enter_direction == EnterDirection.XMINUS:
                left_wall_dist, right_wall_dist = right_wall_dist, left_wall_dist
            elif self.rotation == 1 and self.enter_direction == EnterDirection.ZPLUS:
                left_wall_dist, right_wall_dist = right_wall_dist, left_wall_dist
            elif self.rotation == 3 and self.enter_direction == EnterDirection.ZMINUS:
                left_wall_dist, right_wall_dist = right_wall_dist, left_wall_dist

        # casual straight block
        else:
            if self.rotation in [0, 2]:  # vertical
                left_point = self.top_left_corner()
                left_point[1] = pos[1]  # set y to car's y for distance calculation
                left_point[2] = pos[2]  # set z to car's z for distance calculation

                left_wall_dist = np.linalg.norm(pos - left_point)

                right_point = self.top_right_corner()
                right_point[1] = pos[1]  # set y to car's y for distance calculation
                right_point[2] = pos[2]  # set z to car's z for distance calculation

                right_wall_dist = np.linalg.norm(pos - right_point)

                if self.rotation == 0 and self.enter_direction == EnterDirection.ZPLUS:
                    left_wall_dist, right_wall_dist = right_wall_dist, left_wall_dist
                elif (
                    self.rotation == 2 and self.enter_direction == EnterDirection.ZMINUS
                ):
                    left_wall_dist, right_wall_dist = right_wall_dist, left_wall_dist
            else:  # horizontal
                top_point = self.top_left_corner()
                top_point[1] = pos[1]  # set y to car's y
                top_point[0] = pos[0]  # set x to car's x for distance calculation

                left_wall_dist = np.linalg.norm(pos - top_point)

                bottom_point = self.bottom_left_corner()
                bottom_point[1] = pos[1]  # set y to car's y
                bottom_point[0] = pos[0]  # set x to car's x for distance calculation

                right_wall_dist = np.linalg.norm(pos - bottom_point)

                if self.rotation == 1 and self.enter_direction == EnterDirection.XMINUS:
                    left_wall_dist, right_wall_dist = right_wall_dist, left_wall_dist
                elif (
                    self.rotation == 3 and self.enter_direction == EnterDirection.XPLUS
                ):
                    left_wall_dist, right_wall_dist = right_wall_dist, left_wall_dist

        if self.name == "StadiumRoadMainStartLine":
            left_wall_dist, right_wall_dist = right_wall_dist, left_wall_dist

        return (
            (left_wall_dist - 4.5) / _WALL_DISTANCE_SCALE,
            (right_wall_dist - 4.5) / _WALL_DISTANCE_SCALE,
        )


@dataclass
class Road:
    blocks: list[RoadBlock]

    def __init__(self, blocks: list[RoadBlock]):
        self.blocks = blocks

        self.patch_enter_directions()

    def patch_enter_directions(self) -> None:
        for index, block in enumerate(self.blocks):
            prev_block = self.blocks[index - 1] if index > 0 else None
            block.update_enter_direction(prev_block)

    def get_closest_block(self, x: float, y: float, z: float) -> RoadBlock | None:
        pos = np.array([x, y, z])
        closest_block = None
        closest_dist = float("inf")

        for block in self.blocks:
            dist = np.linalg.norm(pos - block.center_xyz)
            if dist < closest_dist:
                closest_dist = dist
                closest_block = block

        return closest_block

    def get_3_closest_blocks(self, x: float, y: float, z: float) -> list[RoadBlock]:
        pos = np.array([x, y, z])
        blocks_with_dist = [
            (block, np.linalg.norm(pos - block.center_xyz)) for block in self.blocks
        ]
        blocks_with_dist.sort(key=lambda x: x[1])
        return [b[0] for b in blocks_with_dist[:3]]

    def get_current_block(self, x: float, y: float, z: float) -> RoadBlock | None:
        pos = np.array([x, y, z])
        for block in self.blocks:
            tl = block.top_left_corner()
            br = block.bottom_right_corner()
            min_x, max_x = tl[0], br[0]
            min_z, max_z = tl[2], br[2]
            min_y = tl[1]
            max_y = br[1]

            if (
                min_x <= pos[0] <= max_x
                # and min_y <= pos[1] <= max_y
                and min_z <= pos[2] <= max_z
            ):
                return block

        return None
