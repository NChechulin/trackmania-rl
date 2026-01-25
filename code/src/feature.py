from dataclasses import asdict, dataclass
import numpy as np

Vec3D = np.ndarray


@dataclass
class FeatureVector:
    # core state
    speed: float
    position: Vec3D
    position_delta: Vec3D
    speed_vec: Vec3D
    orientation: Vec3D
    forward_vec: Vec3D

    # progress
    total_distance: float

    def __dict__(self) -> dict:
        return asdict(self)
