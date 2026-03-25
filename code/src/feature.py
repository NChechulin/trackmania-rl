from dataclasses import asdict, dataclass
import numpy as np

Vec3D = np.ndarray


@dataclass
class FeatureVector:
    # core state
    speed: float
    speed_ema: float
    position: Vec3D
    position_delta: Vec3D
    speed_vec: Vec3D
    orientation: Vec3D
    forward_vec: Vec3D
    track_progress: float
    distance_to_centerline: Vec3D

    def __dict__(self) -> dict:
        return asdict(self)
