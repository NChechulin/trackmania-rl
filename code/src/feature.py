from dataclasses import asdict, dataclass, fields
import numpy as np
import torch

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
    to_next_centerline_vec: Vec3D
    distance_to_centerline: Vec3D
    is_moving_backwards: float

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
