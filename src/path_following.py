import numpy as np
from config import CONFIG, PathFollowingConfig
from data_types import Command, Path, Point, State
from loguru import logger
from utils import angle_diff


class Path_Ray:
    def __init__(self, from_pos: Point, to_pos: Point, lookahead_dist: float) -> None:
        """
        Instantiate a path ray from one point to another, including the lookahead ray
        placed a set lookahead distance before the end point.
        """
        self.o = np.array(from_pos, dtype=float)
        self.v = np.array([to_pos[0] - from_pos[0], to_pos[1] - from_pos[1]], dtype=float)
        norm = np.linalg.norm(self.v)
        if norm != 0:
            self.v /= norm

        self._lookahead_dist = lookahead_dist
        self.lookahead_o = np.array(to_pos, dtype=float) - lookahead_dist * self.v
        self.lookahead_v = np.array([-self.v[1], self.v[0]], dtype=float)

        self._state_sign = self._cross_sign(from_pos)

    def _cross_sign(self, ref_pos: Point) -> int:
        """
        Given a reference point, find the sign of the cross product between the lookahead vector
        and the vector from the reference point to the lookahead point. Returns 1 if positive, -1 if negative,
        and 0 if cross product is 0.
        """
        ref_vector = np.array([ref_pos[0] - self.lookahead_o[0], ref_pos[1] - self.lookahead_o[1]])
        # Calculate cross product
        cross = ref_vector[0] * self.lookahead_v[1] + ref_vector[1] * self.lookahead_v[0]
        if cross > 0:
            cross = 1
        elif cross < 0:
            cross = -1
        return cross

    def crossed_line(self, ref_pos: Point) -> bool:
        """
        Determine if the reference point has passed the lookahead line.
        """
        return self._cross_sign(ref_pos) != self._state_sign


class PathFollower:
    """
    PID Controller used to follow the path.
    """

    def __init__(
        self,
        cfg: PathFollowingConfig = CONFIG.path_following,
    ) -> None:
        """
        Instantiate Path Follower. Works in the control frame: positions (x, y) in cm (x east, y south),
        heading in degrees (0 = north, clockwise positive).
        """
        self._cfg = cfg
        self._lookahead_dist = cfg.lookahead_dist
        self._goal_tolerance = cfg.goal_tolerance
        self._heading_threshold = cfg.heading_threshold
        self._translational_speed = cfg.translational_speed
        self._rotational_speed = cfg.rotational_speed
        self._path: Path | None = None
        self._tgt_waypoint_idx: int = 0

    def setup(self, path: Path) -> None:
        """
        Set the path and gains, not in init in case reset is required, and to reuse same class object.
        """
        self._path = path
        if len(path.waypoints) > 1:
            self._tgt_waypoint_idx = 1
            self._tgt_path_ray = Path_Ray(self._path.waypoints[0], self._path.waypoints[1], self._lookahead_dist)
        else:
            self._tgt_waypoint_idx = 0
            self._tgt_path_ray = None

        logger.info(f"number of waypoints: {len(path.waypoints)}")
        return

    def reset(self, current_state: State | None = None) -> None:
        """
        Resume path following after a pause (e.g. local avoidance). The path is kept; if the current state is given,
        the target jumps to the closest waypoint at or after the current target, so the robot doesn't drive back
        to a waypoint it already passed while avoiding.
        """
        if self._path is None or not self._path.waypoints or current_state is None:
            return

        x, y = current_state.position
        remaining = self._path.waypoints[self._tgt_waypoint_idx :]
        dists = [np.hypot(wx - x, wy - y) for wx, wy in remaining]
        self._tgt_waypoint_idx += int(np.argmin(dists))
        logger.debug(f"Path follower reset, target waypoint idx={self._tgt_waypoint_idx}")

    def _update_lookahead(self, current_state: State) -> bool:
        """
        Switch to the next lookahead point in the series. Returns True if the goal is reached in this update phase.
        """
        logger.info("Switching to next target")
        if self._tgt_waypoint_idx >= len(self._path.waypoints) - 2:
            self._tgt_waypoint_idx = len(self._path.waypoints) - 1
            return True
        self._tgt_waypoint_idx += 1

        i = self._tgt_waypoint_idx
        self._tgt_path_ray = Path_Ray(self._path.waypoints[i], self._path.waypoints[i + 1], self._lookahead_dist)

        # Keep iterating through lookahead points that have already been crossed (in case more than one
        # point has been passed in one go)
        while self._tgt_path_ray.crossed_line(current_state.position):
            if i >= len(self._path.waypoints) - 1:
                return True
            i += 1
            self._tgt_path_ray = Path_Ray(self._path.waypoints[i], self._path.waypoints[i + 1], self._lookahead_dist)
        self._tgt_waypoint_idx = i
        logger.info(f"New target index: {i}")

        return False

    def _state_delta(self, current_state: State) -> tuple[float, float]:
        """
        Calculate difference between current state and target position. Returns Euclidean distance and heading difference.
        """
        target_pos = self._path.waypoints[self._tgt_waypoint_idx]
        dx = target_pos[0] - current_state.position[0]  # east
        dy = target_pos[1] - current_state.position[1]  # south (y down)

        # 0 deg = north (-y), 90 deg = east (+x), clockwise positive
        target_heading = float(np.degrees(np.arctan2(dx, -dy)))

        logger.debug(f"Current State={current_state} Target Pos={target_pos}, Target Heading={target_heading}")

        delta_pos = float(np.hypot(dx, dy))
        delta_heading = angle_diff(current_state.heading, target_heading)
        if np.abs(delta_heading) < self._heading_threshold:
            delta_heading = 0

        logger.debug(f"Delta Pos={delta_pos} Delta Heading={delta_heading}")
        return delta_pos, delta_heading

    def next(self, current_state: State, dt: float) -> tuple[Command, bool] | None:
        """
        Generate new commands given the current_state, calculates target state and returns the command and True if goal reached.
        """
        if not self._path:
            logger.error("Call setup() before iterating.")
            return None

        turn_multiplier = self._rotational_speed / 180.0

        delta_pos, delta_heading = self._state_delta(current_state=current_state)

        # TODO: Remove commenting below if new implementation functions
        # if delta_pos <= self._lookahead_dist and self._tgt_waypoint_idx < len(self._path.waypoints) - 1:
        #     self._tgt_waypoint_idx += 1
        #     return self.next(current_state=current_state, dt=dt)
        # elif delta_pos < self._goal_tolerance and self._tgt_waypoint_idx == len(self._path.waypoints) - 1:
        #     return Command(), True
        if self._tgt_path_ray.crossed_line(current_state.position):
            goal_reached = self._update_lookahead(current_state=current_state)
            if goal_reached:
                # If the lookahead point is just the goal, we cannot skip ahead to the point after
                # and must continue tracking to it
                # even after passing the lookahead ray. This means not doing anything special in this section.
                pass
            else:
                self.next(current_state=current_state, dt=dt)

        if abs(delta_heading) > self._cfg.turn_threshold:
            turn = int(self._rotational_speed + abs(delta_heading) * turn_multiplier)
            d = 1 if delta_heading >= 0 else -1
            return Command(motor_left_speed=d * turn, motor_right_speed=-d * turn), False
        else:
            return Command(motor_left_speed=self._translational_speed, motor_right_speed=self._translational_speed), False
