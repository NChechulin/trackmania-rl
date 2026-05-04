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
    - track_direction_local: local unit direction of the immediate track tangent.
    - future_direction_5m_local: local unit direction 5m ahead on the centerline.
    - future_direction_15m_local: local unit direction 15m ahead on the centerline.
    - future_direction_30m_local: local unit direction 30m ahead on the centerline.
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
    track_direction_local: Vec3D
    future_direction_5m_local: Vec3D
    future_direction_15m_local: Vec3D
    future_direction_30m_local: Vec3D
    # road-related features
    wall_cosine: float
    distance_to_wall_1: float
    distance_to_wall_2: float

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
                out[f"{name}_y"] = float(arr[1])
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
                flat.extend([float(x) for x in arr])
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

    @classmethod
    def from_flat_dict(cls, d: dict):
        kwargs = {}
        for f in fields(cls):
            name = f.name
            if f"{name}_x" in d and f"{name}_y" in d and f"{name}_z" in d:
                kwargs[name] = np.array(
                    [d[f"{name}_x"], d[f"{name}_y"], d[f"{name}_z"]], dtype=float
                )
            else:
                # allow missing numeric keys to be created from strings/numbers
                kwargs[name] = d.get(name)
        return cls(**kwargs)

    @classmethod
    def from_flat_numpy(cls, arr: np.ndarray):
        arr = np.asarray(arr).ravel()
        idx = 0
        kwargs = {}
        for f in fields(cls):
            # determine if field is a 3-vector by checking the annotation alias Vec3D
            ann = cls.__annotations__.get(f.name)
            is_vec = ann is Vec3D or ann is np.ndarray
            if is_vec:
                vals = arr[idx : idx + 3].astype(float)
                kwargs[f.name] = np.array(
                    [float(vals[0]), float(vals[1]), float(vals[2])]
                )
                idx += 3
            else:
                kwargs[f.name] = float(arr[idx])
                idx += 1
        return cls(**kwargs)

    @classmethod
    def from_flat_torch(cls, tensor):
        if isinstance(tensor, torch.Tensor):
            return cls.from_flat_numpy(tensor.detach().cpu().numpy())
        else:
            return cls.from_flat_numpy(np.asarray(tensor))

    def __dict__(self) -> dict:
        return asdict(self)
