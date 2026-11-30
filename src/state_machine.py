from data_types import Command, Map, Mode, Path, SensorData, State
from local_avoidance import LocalAvoider
from loguru import logger
from map_handler import MapHandler
from path_following import PathFollower
from path_planning import PathPlanner
from pose_estimation import PoseEstimator
from utils import cm_to_cell_index

COMMAND_STOP = Command(motor_left_speed=0, motor_right_speed=0, leds_top=(0, 0, 0))
COMMAND_KIDNAPPED = Command(motor_left_speed=0, motor_right_speed=0, leds_top=(32, 0, 0))
COMMAND_RESTART = Command(motor_left_speed=0, motor_right_speed=0, leds_top=(0, 0, 32))
COMMAND_GOAL_REACHED = Command(motor_left_speed=0, motor_right_speed=0, leds_top=(0, 32, 0))
COMMAND_ERROR = Command(motor_left_speed=0, motor_right_speed=0, leds_top=(32, 0, 32))


class StateMachine:
    """
    Defines the Real-time State Machine used to Control Robot.
    """

    def __init__(
        self,
        map: Map,
        path: Path,
        map_handler: MapHandler,
        path_planner: PathPlanner,
        pose_estimator: PoseEstimator,
        path_follower: PathFollower,
        local_avoider: LocalAvoider,
        prune: bool = True,
        lookahead_distance: int = 5,
    ) -> None:
        """
        Instantiate instance of State Machine for Robot Operation.
        The path follower must already be set up with the initial path.
        prune / lookahead_distance are forwarded to the path planner when re-planning after a kidnapping.
        """
        self._mode: Mode = Mode.PATH_FOLLOWING
        # control frame (x, y) cm; map.start_state is in grid cells, so start from the filter's estimate
        self._current_state: State = pose_estimator.get_estimate()
        self._prune = prune
        self._lookahead_distance = lookahead_distance

        self._map = map
        self._path = path
        self._map_handler: MapHandler = map_handler
        self._path_planner: PathPlanner = path_planner
        self._path_follower: PathFollower = path_follower
        self._pose_estimator: PoseEstimator = pose_estimator
        self._local_avoider: LocalAvoider = local_avoider

    @property
    def mode(self) -> Mode:
        """Current operating mode of the State Machine."""
        return self._mode

    def get_path(self) -> Path:
        """
        Return the path that the robot is following, used when in Kidnapped state and a new Path generated.
        """
        return self._path

    def step(self, sensor_data: SensorData) -> Command:
        """
        Defines what instructions to send to robot.
        """
        if self._mode in (Mode.PATH_FOLLOWING, Mode.LOCAL_AVOIDANCE):
            left_speed, right_speed = sensor_data.motor_speeds[0], sensor_data.motor_speeds[1]
            self._pose_estimator.move(left_speed, right_speed, sensor_data.dt)
            self._pose_estimator.sense(sensor_data)
            self._current_state = self._pose_estimator.get_estimate()

        kidnapped = self._pose_estimator.is_kidnapped(self._current_state, sensor_data)
        if kidnapped:
            logger.debug("Robot is Kidnapped")
            self._mode = Mode.KIDNAPPED
        elif not kidnapped and self._mode == Mode.KIDNAPPED:
            logger.debug("Robot no longer Kidnapped, Reset to Path Planner.")
            self._mode = Mode.RESTART
        elif self._mode in (Mode.PATH_FOLLOWING, Mode.LOCAL_AVOIDANCE):
            if self._local_avoider.should_activate(sensor_data):
                logger.debug("Robot is entering local avoidance")
                self._mode = Mode.LOCAL_AVOIDANCE
            elif self._mode == Mode.LOCAL_AVOIDANCE:
                logger.debug("Robot no longer avoiding, returning to Path Following")
                self._mode = Mode.PATH_FOLLOWING
                self._path_follower.reset(self._current_state)

        match self._mode:
            case Mode.KIDNAPPED:
                return COMMAND_KIDNAPPED

            case Mode.RESTART:
                cam = sensor_data.pose_from_camera
                if cam is None or cam.heading is None:
                    logger.debug("[MODE=RESTART] No Camera Pose (with heading) Available.")
                    return COMMAND_KIDNAPPED

                # robot was moved: re-initialise the particle cloud around the camera pose
                self._pose_estimator.reset(cam)
                self._current_state = cam
                start_cell = cm_to_cell_index(cam.position, self._map.cell_resolution, self._map.dimensions)
                self._map.start_state = State(position=start_cell, heading=cam.heading)

                logger.debug("[MODE=RESTART] Regenerating Path..")
                path, _, _ = self._path_planner.plan(
                    map=self._map, prune=self._prune, lookahead_distance=self._lookahead_distance
                )
                if not path:
                    logger.error("[MODE=RESTART] Unable to generate Path.")
                    self._mode = Mode.ERROR
                    return COMMAND_ERROR

                self._path = path
                self._path_follower.setup(path)
                self._mode = Mode.PATH_FOLLOWING
                logger.debug("[MODE=RESTART] Updated Robot to Path Following")
                return COMMAND_RESTART

            case Mode.LOCAL_AVOIDANCE:
                cmd = self._local_avoider.avoid(self._current_state, sensor_data)
                logger.debug(f"[MODE=LOCAL_AVOIDANCE] Avoiding Local Obstacle, cmd={cmd}")
                return cmd

            case Mode.PATH_FOLLOWING:
                step = self._path_follower.next(self._current_state, sensor_data.dt)
                if step:
                    cmd, goal_reached = step
                    if goal_reached:
                        logger.debug("[MODE=PATH_FOLLOWING] Goal Reached")
                        self._mode = Mode.GOAL_REACHED
                        return COMMAND_GOAL_REACHED
                    logger.debug(f"[MODE=PATH_FOLLOWING] Following Path, cmd={cmd}")
                    return cmd

            case Mode.GOAL_REACHED:
                return COMMAND_GOAL_REACHED

            case Mode.ERROR:
                return COMMAND_ERROR

        logger.error("Unable to match Mode")
        return COMMAND_ERROR
