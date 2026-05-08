from dataclasses import asdict, dataclass, fields
import numpy as np
import torch

Vec3D = np.ndarray


@dataclass
class FeatureVector:
    """Normalized observation features for the Trackmania policy.

    Fields:
    - speed_norm: vehicle speed magnitude normalized by the configured scale.
    - speed_ema_norm: exponential moving average of normalized speed.
    - forward_speed_norm: signed forward velocity in the car-local frame.
    - lateral_speed_norm: signed sideways velocity in the car-local frame.
    - lateral_error_norm: signed lateral offset from the centerline.
    - heading_error_norm: signed heading mismatch against the track direction.
    - track_progress: normalized progress along the lap centerline.
    - progress_delta: change in normalized progress since the previous step.
    - acceleration_norm: change in speed_norm over time.
    - angular_velocity_norm: change in yaw over time, normalized by pi.
    - velocity_local: world velocity projected into the car-local frame.
    - position_delta_local: step-to-step displacement projected locally.
    - to_centerline_local: vector from the car to the projected centerline point.
    - lateral_error_5m: signed lateral offset from centerline at 5m lookahead.
    - heading_error_5m: signed heading error at 5m lookahead.
    - lateral_error_15m: signed lateral offset from centerline at 15m lookahead.
    - heading_error_15m: signed heading error at 15m lookahead.
    - lateral_error_30m: signed lateral offset from centerline at 30m lookahead.
    - heading_error_30m: signed heading error at 30m lookahead.
    """

    speed_norm: float
    speed_ema_norm: float
    forward_speed_norm: float
    lateral_speed_norm: float
    lateral_error_norm: float
    heading_error_norm: float
    track_progress: float
    progress_delta: float
    acceleration_norm: float
    angular_velocity_norm: float
    velocity_local: Vec3D
    position_delta_local: Vec3D
    to_centerline_local: Vec3D
    lateral_error_5m: float
    heading_error_5m: float
    lateral_error_15m: float
    heading_error_15m: float
    lateral_error_30m: float
    heading_error_30m: float
    distance_to_left_wall: float
    distance_to_right_wall: float
    is_touching_left_wall: bool
    is_touching_right_wall: bool

    def to_flat_dict(self) -> dict:
        out = {}
        for f in fields(self):
            name = f.name
            val = getattr(self, name)
            if isinstance(val, np.ndarray) or (
                hasattr(val, "__len__")
                and not isinstance(val, (str, bytes))
                and len(val) == 3
            ):
                arr = np.asarray(val)
                out[f"{name}_x"] = float(arr[0])
                # out[f"{name}_y"] = float(arr[1]) # omitting y since it is often near zero and less informative
                out[f"{name}_z"] = float(arr[2])
            else:
                out[name] = (
                    float(val)
                    if isinstance(val, (int, float, np.floating, np.integer))
                    else val
                )
        return out

    def to_flat_numpy(self, dtype: np.dtype = np.float32) -> np.ndarray:
        flat = []
        for f in fields(self):
            val = getattr(self, f.name)
            if isinstance(val, np.ndarray) or (
                hasattr(val, "__len__")
                and not isinstance(val, (str, bytes))
                and len(val) == 3
            ):
                arr = np.asarray(val, dtype=dtype).ravel()
                flat.append(float(arr[0]))
                # flat.append(float(arr[1])) # omitting y since it is often near zero and less informative
                flat.append(float(arr[2]))
            else:
                flat.append(float(val))
        return np.asarray(flat, dtype=dtype)

    def to_flat_torch(self, dtype: str = "float32"):
        try:
            import torch
        except Exception as e:
            raise ImportError("PyTorch is required for to_flat_torch: " + str(e))
        arr = self.to_flat_numpy(dtype=np.float32)
        return torch.from_numpy(arr)

    def __dict__(self) -> dict:
        return asdict(self)
