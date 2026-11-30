import numpy as np
from data_types import Command, Path, State
from loguru import logger
from utils import angle_diff


class PathFollower:
    """
    PID Controller used to follow the path.
    """

    def __init__(
        self,
        lookahead_dist: float = 3.0,
        goal_tolerance: float = 2.0,
        heading_threshold: float = 2.0,
        translational_speed: int = 150,
        rotational_speed: int = 40,
    ) -> None:
        """
        Instantiate Path Follower. Works in the control frame: positions (x, y) in cm (x east, y south),
        heading in degrees (0 = north, clockwise positive).

        Args:
         - lookahead_dist (cm): switch to the next waypoint once closer than this.
         - goal_tolerance (cm): goal is reached once closer than this to the last waypoint.
         - heading_threshold (deg): heading errors below this are treated as 0.
        """
        self._lookahead_dist = lookahead_dist
        self._goal_tolerance = goal_tolerance
        self._heading_threshold = heading_threshold
        self._translational_speed = translational_speed
        self._rotational_speed = rotational_speed
        self._path: Path | None = None
        self._tgt_waypoint_idx: int = 0

    def setup(
        self,
        path: Path,
    ) -> None:
        """
        Set the path and gains, not in init in case reset is required, and to reuse same class object.
        """
        self._path = path
        self._tgt_waypoint_idx = 1 if len(path.waypoints) > 1 else 0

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

        if delta_pos <= self._lookahead_dist and self._tgt_waypoint_idx < len(self._path.waypoints) - 1:
            self._tgt_waypoint_idx += 1
            return self.next(current_state=current_state, dt=dt)
        elif delta_pos < self._goal_tolerance and self._tgt_waypoint_idx == len(self._path.waypoints) - 1:
            return Command(), True

        if abs(delta_heading) > 5:
            turn = int(self._rotational_speed + abs(delta_heading) * turn_multiplier)
            d = 1 if delta_heading >= 0 else -1
            return Command(motor_left_speed=d * turn, motor_right_speed=-d * turn), False
        else:
            return Command(motor_left_speed=self._translational_speed, motor_right_speed=self._translational_speed), False
