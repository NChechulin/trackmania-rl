from tminterface.interface import TMInterface
from clients.base import BaseClient
from feature import FeatureVector
from pathlib import Path
import numpy as np
import pandas as pd
from clients.road import Road, RoadBlock

_SPEED_SCALE = 300.0
_POSITION_DELTA_SCALE = 5.0
_CENTERLINE_DISTANCE_SCALE = 25.0
_FUTURE_LOOKAHEADS = (5.0, 15.0, 30.0)


def distance(a, b) -> float:
    return float(np.linalg.norm(b - a))


class FeatureExtractionClient(BaseClient):
    __prev_pos: np.ndarray | None
    __track_centerline: pd.DataFrame

    def __init__(
        self, centerline_path: Path, track_path: Path, simulation_speed: float = 1.0
    ):
        super().__init__(simulation_speed=simulation_speed)
        self.__track_centerline = pd.read_pickle(centerline_path)
        self.__prev_pos = None
        self._center_positions = self.__track_centerline[
            ["position_x", "position_y", "position_z"]
        ].to_numpy(dtype=float)
        self._center_distances = self.__track_centerline["distance"].to_numpy(
            dtype=float
        )
        self._last_nearest_idx = None
        self._local_search_radius = (
            256  # Expanded from 128 to reduce global fallback frequency
        )
        self.last_feat = None
        self.distance_travelled = 0.0
        self.speed_ema_norm = 0.0
        self._prev_time: int | None = None
        self._prev_speed_norm = 0.0
        self._prev_yaw: float | None = None
        self._prev_track_progress = 0.0
        # Lookahead caching: store last computed distances to avoid recomputation
        self._cached_centerline_distance = None
        self._cached_basis = None
        self._cached_projected_center = None
        self._cache_valid_for_idx = None
        self._cached_errors_5m = None
        self._cached_errors_15m = None
        self._cached_errors_30m = None
        # attempt to load track blocks for wall features
        try:
            from pygbx import Gbx, GbxType

            g = Gbx(str(track_path))
            challenge = g.get_class_by_id(GbxType.CHALLENGE)
            blocks = []
            for block in challenge.blocks:
                if "Road" in block.name:
                    # if "Sculpt" not in block.name:
                    blocks.append(RoadBlock.from_gbx_block(block))
            self._road = Road(blocks)
            self._road.patch_enter_directions()

        except Exception as e:
            print(f"Failed to load track blocks for road features: {e}")
            self._road = None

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

    def _normalize_vector(
        self,
        vec: np.ndarray,
        fallback: np.ndarray | None = None,
    ) -> np.ndarray:
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-12:
            if fallback is None:
                return np.zeros_like(vec, dtype=float)
            return np.asarray(fallback, dtype=float)
        return np.asarray(vec, dtype=float) / norm

    def _basis_from_yaw_pitch_roll(
        self,
        orientation: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        yaw = float(orientation[0])
        pitch = float(orientation[1]) if orientation.shape[0] > 1 else 0.0

        forward = np.array(
            [
                np.cos(yaw) * np.cos(pitch),
                np.sin(pitch),
                np.sin(yaw) * np.cos(pitch),
            ],
            dtype=float,
        )
        forward = self._normalize_vector(forward, np.array([1.0, 0.0, 0.0]))

        up_world = np.array([0.0, 1.0, 0.0], dtype=float)
        # right should point to the car's right-hand side in world coords.
        # Use forward x up to get a right vector with consistent sign.
        right = np.cross(forward, up_world)
        right = self._normalize_vector(right, np.array([0.0, 0.0, 1.0]))
        up = self._normalize_vector(np.cross(right, forward), up_world)

        basis = np.stack([forward, right, up], axis=0)
        return basis, forward, right, up

    def _basis_from_velocity(
        self,
        velocity: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute basis from world velocity vector.

        Forward direction is derived from velocity (projected to horizontal plane).
        Right and up are computed to form an orthonormal basis.
        """
        up_world = np.array([0.0, 1.0, 0.0], dtype=float)

        # Project velocity onto horizontal plane (remove y component)
        velocity_h = np.asarray(velocity, dtype=float)
        velocity_h[1] = 0.0

        # Forward is the normalized horizontal velocity
        forward = self._normalize_vector(velocity_h, np.array([1.0, 0.0, 0.0]))

        # Right is perpendicular to forward in the horizontal plane
        right = np.cross(forward, up_world)
        right = self._normalize_vector(right, np.array([0.0, 0.0, 1.0]))

        # Up is vertical (cross(right, forward) ensures orthogonality)
        up = self._normalize_vector(np.cross(right, forward), up_world)

        basis = np.stack([forward, right, up], axis=0)
        return basis, forward, right, up

    def _world_to_local(self, vec: np.ndarray, basis: np.ndarray) -> np.ndarray:
        # Basis rows: [forward, right, up].
        # Project the world vector into the car's plane (remove up component)
        # then express it in the car-local forward/right coordinates.
        v = np.asarray(vec, dtype=float)
        forward = basis[0]
        right = basis[1]
        up = basis[2]

        # remove vertical component relative to car's up
        v_plane = v - up * float(np.dot(up, v))

        f_comp = float(np.dot(forward, v_plane))
        r_comp = float(np.dot(right, v_plane))
        # keep up component explicit (should be ~0 after projection)
        u_comp = float(np.dot(up, v))
        return np.array([f_comp, r_comp, u_comp], dtype=float)

    def _sample_centerline_position(self, distance_along_track: float) -> np.ndarray:
        clipped_distance = float(
            np.clip(
                distance_along_track,
                self._center_distances[0],
                self._center_distances[-1],
            )
        )
        x = float(
            np.interp(
                clipped_distance,
                self._center_distances,
                self._center_positions[:, 0],
            )
        )
        y = float(
            np.interp(
                clipped_distance,
                self._center_distances,
                self._center_positions[:, 1],
            )
        )
        z = float(
            np.interp(
                clipped_distance,
                self._center_distances,
                self._center_positions[:, 2],
            )
        )
        return np.array([x, y, z], dtype=float)

    def _track_direction_local(
        self,
        basis: np.ndarray,
        projected_center: np.ndarray,
        centerline_distance: float,
        lookahead: float,
    ) -> np.ndarray:
        future_point = self._sample_centerline_position(centerline_distance + lookahead)
        direction_world = self._normalize_vector(
            future_point - projected_center, basis[0]
        )
        direction_local = self._world_to_local(direction_world, basis)
        return self._normalize_vector(direction_local, np.array([1.0, 0.0, 0.0]))

    def _compute_lookahead_errors(
        self,
        curr_pos: np.ndarray,
        basis: np.ndarray,
        centerline_distance: float,
        lookahead: float,
    ) -> tuple[float, float]:
        """Compute lateral and heading errors at a given lookahead distance.

        Returns:
            (lateral_error_norm, heading_error_norm)
        """
        # Get the centerline point at the lookahead distance
        future_center = self._sample_centerline_position(
            centerline_distance + lookahead
        )

        # Compute lateral error: perpendicular distance in local frame
        to_future_local = (
            self._world_to_local(future_center - curr_pos, basis)
            / _CENTERLINE_DISTANCE_SCALE
        )
        lateral_error = float(to_future_local[1])

        # Compute heading error: direction toward the lookahead point
        direction_world = self._normalize_vector(future_center - curr_pos, basis[0])
        direction_local = self._world_to_local(direction_world, basis)
        heading_error = float(
            self._wrap_angle(np.arctan2(direction_local[1], direction_local[0])) / np.pi
        )

        return lateral_error, heading_error

    def _wrap_angle(self, angle: float) -> float:
        return float((angle + np.pi) % (2.0 * np.pi) - np.pi)

    def _find_nearest_idx(self, curr_pos: np.ndarray) -> int:
        n = self._center_positions.shape[0]
        if self._last_nearest_idx is None:
            dists = np.linalg.norm(self._center_positions - curr_pos, axis=1)
            return int(np.argmin(dists))

        # Try with expanded local search radius first before global fallback
        left = max(0, self._last_nearest_idx - self._local_search_radius)
        right = min(n, self._last_nearest_idx + self._local_search_radius + 1)
        local_positions = self._center_positions[left:right]
        local_dists = np.linalg.norm(local_positions - curr_pos, axis=1)
        local_best_offset = int(np.argmin(local_dists))
        local_best_idx = left + local_best_offset
        local_best_dist = float(local_dists[local_best_offset])

        # Only fall back to global search if local result is very far away
        if local_best_dist > 50.0:
            dists = np.linalg.norm(self._center_positions - curr_pos, axis=1)
            return int(np.argmin(dists))

        return local_best_idx

    def on_run_step(self, iface: TMInterface, time: int) -> None:
        if time < 0:
            return

        state = iface.get_simulation_state()

        curr_pos = np.array(state.position)
        prev_pos = self.__prev_pos
        orientation = np.array(state.yaw_pitch_roll, dtype=float)

        # Get velocity first to use as basis forward direction
        velocity_world = np.array(state.velocity, dtype=float)
        basis, _, _, _ = self._basis_from_velocity(velocity_world)
        curr_yaw = float(orientation[0])

        if prev_pos is not None:
            self.distance_travelled += distance(curr_pos, prev_pos)

        position_delta = (
            np.array((0.0, 0.0, 0.0)) if prev_pos is None else (curr_pos - prev_pos)
        )

        # find closest point on track centerline and progress along track
        # centerline positions as (N,3) array
        min_idx = self._find_nearest_idx(curr_pos)
        self._last_nearest_idx = min_idx

        centerline_distance, projected_center, next_idx = (
            self._interpolated_track_progress(
                curr_pos=curr_pos,
                center_positions=self._center_positions,
                center_distances=self._center_distances,
                nearest_idx=min_idx,
            )
        )
        total_track_length = float(self._center_distances[-1])
        track_progress = (
            centerline_distance / total_track_length if total_track_length > 0 else 0.0
        )

        progress_delta = 0.0
        if self._prev_time is not None:
            progress_delta = track_progress - self._prev_track_progress

        velocity_local = self._world_to_local(velocity_world, basis) / _SPEED_SCALE
        position_delta_local = (
            self._world_to_local(position_delta, basis) / _POSITION_DELTA_SCALE
        )

        speed_norm = float(state.display_speed / _SPEED_SCALE)
        forward_speed_norm = float(velocity_local[0])
        lateral_speed_norm = float(velocity_local[1])

        projected_center = np.array(projected_center, dtype=float)
        to_centerline_local = (
            self._world_to_local(projected_center - curr_pos, basis)
            / _CENTERLINE_DISTANCE_SCALE
        )
        lateral_error_norm = float(to_centerline_local[1])

        # Check if cached lookahead values are still valid for current position
        use_cache = (
            self._cache_valid_for_idx == min_idx
            and self._cached_centerline_distance is not None
        )

        if use_cache:
            # Reuse cached computations for expensive lookahead calculations
            lateral_error_5m, heading_error_5m = self._cached_errors_5m
            lateral_error_15m, heading_error_15m = self._cached_errors_15m
            lateral_error_30m, heading_error_30m = self._cached_errors_30m
        else:
            # Compute lookahead errors (expensive operations)
            lateral_error_5m, heading_error_5m = self._compute_lookahead_errors(
                curr_pos=curr_pos,
                basis=basis,
                centerline_distance=centerline_distance,
                lookahead=_FUTURE_LOOKAHEADS[0],
            )
            lateral_error_15m, heading_error_15m = self._compute_lookahead_errors(
                curr_pos=curr_pos,
                basis=basis,
                centerline_distance=centerline_distance,
                lookahead=_FUTURE_LOOKAHEADS[1],
            )
            lateral_error_30m, heading_error_30m = self._compute_lookahead_errors(
                curr_pos=curr_pos,
                basis=basis,
                centerline_distance=centerline_distance,
                lookahead=_FUTURE_LOOKAHEADS[2],
            )
            # Cache for next iteration if we're still near the same waypoint
            self._cached_centerline_distance = centerline_distance
            self._cached_basis = basis
            self._cached_projected_center = projected_center
            self._cached_errors_5m = (lateral_error_5m, heading_error_5m)
            self._cached_errors_15m = (lateral_error_15m, heading_error_15m)
            self._cached_errors_30m = (lateral_error_30m, heading_error_30m)
            self._cache_valid_for_idx = min_idx

        # Calculate immediate heading error using the future centerline point (next_idx)
        # instead of the projected center for better lookahead
        future_center_point = self._center_positions[next_idx]
        to_future_local = self._world_to_local(future_center_point - curr_pos, basis)
        heading_error_norm = float(
            self._wrap_angle(np.arctan2(to_future_local[1], to_future_local[0])) / np.pi
        )

        dt_seconds = 0.0
        if self._prev_time is not None:
            dt_seconds = max((time - self._prev_time) / 1000.0, 0.0)

        acceleration_norm = 0.0
        angular_velocity_norm = 0.0
        if dt_seconds > 1e-6:
            acceleration_norm = (speed_norm - self._prev_speed_norm) / dt_seconds
            previous_yaw = curr_yaw if self._prev_yaw is None else self._prev_yaw
            angular_velocity_norm = (
                self._wrap_angle(curr_yaw - previous_yaw) / dt_seconds / np.pi
            )

        self.speed_ema_norm = 0.99 * self.speed_ema_norm + 0.01 * speed_norm

        distance_to_left_wall = 0.0
        distance_to_right_wall = 0.0
        if self._road is not None:
            try:
                block = self._road.get_current_block(*curr_pos)
                if block:
                    distance_to_left_wall, distance_to_right_wall = (
                        block.get_lateral_distance_to_walls(*curr_pos)
                    )

            except Exception:
                pass

        self.last_feat = FeatureVector(
            speed_norm=speed_norm,
            speed_ema_norm=self.speed_ema_norm,
            forward_speed_norm=forward_speed_norm,
            lateral_speed_norm=lateral_speed_norm,
            lateral_error_norm=lateral_error_norm,
            heading_error_norm=abs(heading_error_norm),
            track_progress=track_progress,
            progress_delta=progress_delta,
            acceleration_norm=acceleration_norm,
            angular_velocity_norm=angular_velocity_norm,
            velocity_local=velocity_local,
            position_delta_local=position_delta_local,
            to_centerline_local=to_centerline_local,
            lateral_error_5m=lateral_error_5m,
            heading_error_5m=abs(heading_error_5m),
            lateral_error_15m=lateral_error_15m,
            heading_error_15m=abs(heading_error_15m),
            lateral_error_30m=lateral_error_30m,
            heading_error_30m=abs(heading_error_30m),
            # default wall features
            distance_to_left_wall=distance_to_left_wall,
            distance_to_right_wall=distance_to_right_wall,
            is_touching_left_wall=(distance_to_left_wall < 1e-2) * 1.0,
            is_touching_right_wall=(distance_to_right_wall < 1e-2) * 1.0,
        )

        # were outside the track
        if (
            self.last_feat.is_touching_left_wall
            and self.last_feat.is_touching_right_wall
        ):
            self.last_feat.progress_delta = -self.last_feat.track_progress
            self.last_feat.track_progress = 0.0

        # compute wall features if road data available

        # if time % 500 == 0:
        #     current_block = self._road.get_current_block(*curr_pos)
        #     if not current_block:
        #         current_block = self._road.get_closest_block(*curr_pos)
        #     print(f"Time: {time}\t{current_block}")
        #     distances = current_block.get_lateral_distance_to_walls(*curr_pos)
        #     print(f"Distances to walls: left: {distances[0]}\tright: {distances[1]}")

        self.__prev_pos = curr_pos.copy()
        self._prev_time = time
        self._prev_speed_norm = speed_norm
        self._prev_yaw = curr_yaw
        self._prev_track_progress = track_progress
