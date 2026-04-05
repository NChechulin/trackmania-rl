from tminterface.interface import TMInterface
from clients.base import BaseClient
from feature import FeatureVector
from pathlib import Path
import numpy as np
import pandas as pd


def distance(a, b) -> float:
    return float(np.linalg.norm(b - a))


class FeatureExtractionClient(BaseClient):
    __prev_pos: np.ndarray | None
    __track_centerline: pd.DataFrame

    def __init__(self, centerline_path: Path, simulation_speed: float = 1.0):
        super().__init__(simulation_speed=simulation_speed)
        self.__track_centerline = pd.read_pickle(centerline_path)
        self.__prev_pos = None
        self._center_positions = self.__track_centerline[
            ["position_x", "position_y", "position_z"]
        ].to_numpy(dtype=float)
        self._center_distances = self.__track_centerline["distance"].to_numpy(dtype=float)
        self._last_nearest_idx = None
        self._local_search_radius = 128
        self.last_feat = None
        self.distance_travelled = 0.0
        self.speed_ema = 0.0

    def on_deregistered(self, iface):
        print("Client deregistered")

    def on_registered(self, iface: TMInterface) -> None:
        super().on_registered(iface)

    def _project_point_to_segment(
        self,
        p: np.ndarray,
        a: np.ndarray,
        b: np.ndarray,
    ) -> tuple[np.ndarray, float]:
        ab = b - a
        denom = float(np.dot(ab, ab))
        if denom <= 1e-12:
            return a, 0.0
        t = float(np.dot(p - a, ab) / denom)
        t = max(0.0, min(1.0, t))
        proj = a + t * ab
        return proj, t

    def _interpolated_track_progress(
        self,
        curr_pos: np.ndarray,
        center_positions: np.ndarray,
        center_distances: np.ndarray,
        nearest_idx: int,
    ) -> tuple[float, np.ndarray, int]:
        n = center_positions.shape[0]
        best_progress = float(center_distances[nearest_idx])
        best_proj = center_positions[nearest_idx]
        best_dist = float(np.linalg.norm(curr_pos - best_proj))
        best_next_idx = min(nearest_idx + 1, n - 1)

        candidate_segments = []
        if nearest_idx > 0:
            candidate_segments.append((nearest_idx - 1, nearest_idx))
        if nearest_idx < n - 1:
            candidate_segments.append((nearest_idx, nearest_idx + 1))

        for i, j in candidate_segments:
            a = center_positions[i]
            b = center_positions[j]
            proj, t = self._project_point_to_segment(curr_pos, a, b)
            dist_to_seg = float(np.linalg.norm(curr_pos - proj))
            progress_ij = float(
                center_distances[i] + t * (center_distances[j] - center_distances[i])
            )
            if dist_to_seg < best_dist:
                best_dist = dist_to_seg
                best_progress = progress_ij
                best_proj = proj
                best_next_idx = j

        return best_progress, best_proj, best_next_idx

    def _find_nearest_idx(self, curr_pos: np.ndarray) -> int:
        n = self._center_positions.shape[0]
        if self._last_nearest_idx is None:
            dists = np.linalg.norm(self._center_positions - curr_pos, axis=1)
            return int(np.argmin(dists))

        left = max(0, self._last_nearest_idx - self._local_search_radius)
        right = min(n, self._last_nearest_idx + self._local_search_radius + 1)
        local_positions = self._center_positions[left:right]
        local_dists = np.linalg.norm(local_positions - curr_pos, axis=1)
        local_best_offset = int(np.argmin(local_dists))
        local_best_idx = left + local_best_offset

        # If local result looks suspiciously far, recover with a global search.
        if float(local_dists[local_best_offset]) > 30.0:
            dists = np.linalg.norm(self._center_positions - curr_pos, axis=1)
            return int(np.argmin(dists))

        return local_best_idx

    def on_run_step(self, iface: TMInterface, time: int) -> None:
        if time < 0:
            return

        state = iface.get_simulation_state()

        curr_pos = np.array(state.position)
        prev_pos = self.__prev_pos

        if prev_pos is not None:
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
        min_idx = self._find_nearest_idx(curr_pos)
        self._last_nearest_idx = min_idx

        centerline_distance, projected_center, next_idx = self._interpolated_track_progress(
            curr_pos=curr_pos,
            center_positions=self._center_positions,
            center_distances=self._center_distances,
            nearest_idx=min_idx,
        )
        total_track_length = float(self._center_distances[-1])
        track_progress = (
            centerline_distance / total_track_length if total_track_length > 0 else 0.0
        )

        to_next_centerline_vec = self._center_positions[next_idx] - curr_pos

        def is_moving_backwards(velocity, forward):
            v = np.asarray(velocity, dtype=float)
            f = np.asarray(forward, dtype=float)

            # normalize (important)
            v_norm = v / (np.linalg.norm(v) + 1e-8)
            f_norm = f / (np.linalg.norm(f) + 1e-8)

            alignment = np.dot(v_norm, f_norm)

            return alignment < 0

        self.last_feat = FeatureVector(
            speed=state.display_speed,
            speed_ema=self.speed_ema,
            position=curr_pos,
            position_delta=position_delta,
            speed_vec=np.array(state.velocity),
            orientation=orientation,
            forward_vec=forward_vec,
            track_progress=track_progress,
            to_next_centerline_vec=to_next_centerline_vec,
            distance_to_centerline=(curr_pos - projected_center),
            is_moving_backwards=is_moving_backwards(state.velocity, forward_vec),
        )

        self.__prev_pos = curr_pos.copy()
