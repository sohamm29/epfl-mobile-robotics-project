from loguru import logger

from src.config import CONFIG, AppConfig
from src.data_types import Command, Map, Mode, Path, SensorData, State
from src.local_avoidance import LocalAvoider
from src.map_handler import MapHandler
from src.path_following import PathFollower
from src.path_planning import PathPlanner
from src.pose_estimation import PoseEstimator
from src.utils import cm_to_cell_index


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
        prune: bool | None = None,
        max_prune_dist: int | None = None,
        cfg: AppConfig = CONFIG,
    ) -> None:
        """
        Instantiate instance of State Machine for Robot Operation.
        The path follower must already be set up with the initial path.
        prune / max_prune_dist are forwarded to the path planner when re-planning after a kidnapping.
        """
        self._cfg = cfg
        self._mode: Mode = Mode.PATH_FOLLOWING
        # control frame (x, y) cm; map.start_state is in grid cells, so start from the filter's estimate
        self._current_state: State = pose_estimator.get_estimate()
        self._prune = cfg.path_planning.prune if prune is None else prune
        self._max_prune_dist = cfg.path_planning.max_prune_dist if max_prune_dist is None else max_prune_dist

        self._cmd_stop = Command(motor_left_speed=0, motor_right_speed=0, leds_top=cfg.state_machine.led_stop)
        self._cmd_kidnapped = Command(motor_left_speed=0, motor_right_speed=0, leds_top=cfg.state_machine.led_kidnapped)
        self._cmd_restart = Command(motor_left_speed=0, motor_right_speed=0, leds_top=cfg.state_machine.led_restart)
        self._cmd_goal_reached = Command(motor_left_speed=0, motor_right_speed=0, leds_top=cfg.state_machine.led_goal_reached)
        self._cmd_error = Command(motor_left_speed=0, motor_right_speed=0, leds_top=cfg.state_machine.led_error)

        self._map = map
        self._path = path
        self._map_handler = map_handler
        self._path_planner = path_planner
        self._path_follower = path_follower
        self._pose_estimator = pose_estimator
        self._local_avoider = local_avoider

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
            # robot is kidnapped
            self._mode = Mode.KIDNAPPED
        elif not kidnapped and self._mode == Mode.KIDNAPPED:
            # robot no longer kidnapped, reset to path planning
            self._mode = Mode.RESTART
        elif self._mode in (Mode.PATH_FOLLOWING, Mode.LOCAL_AVOIDANCE):
            if self._local_avoider.should_activate(sensor_data):
                # robot entering local avoidance
                self._mode = Mode.LOCAL_AVOIDANCE
            elif self._mode == Mode.LOCAL_AVOIDANCE:
                # robot no longer locally avoiding, back to path following
                self._mode = Mode.PATH_FOLLOWING
                self._path_follower.reset(self._current_state)

        match self._mode:
            case Mode.KIDNAPPED:
                logger.info("[MODE=KIDNAPPED] Robot is Kidnapped.")
                return self._cmd_kidnapped

            case Mode.RESTART:
                cam = sensor_data.pose_from_camera
                if cam is None or cam.heading is None:
                    logger.error("[MODE=RESTART] No Camera Pose (with heading) Available.")
                    return self._cmd_kidnapped

                # robot was moved: re-initialise the particle cloud around the camera pose
                self._pose_estimator.reset(cam)
                self._current_state = cam
                start_cell = cm_to_cell_index(cam.position, self._map.cell_resolution, self._map.dimensions)
                self._map.start_state = State(position=start_cell, heading=cam.heading)

                logger.info("[MODE=RESTART] Regenerating Path..")
                path, _, _ = self._path_planner.plan(map=self._map, prune=self._prune, max_prune_dist=self._max_prune_dist)

                if not path:
                    logger.error("[MODE=RESTART] Unable to generate Path.")
                    self._mode = Mode.ERROR
                    return self._cmd_error

                logger.info(f"[MODE=RESTART] New Path Found, Path Len={len(path.waypoints)}")
                self._path = path
                self._path_follower.setup(path)
                self._mode = Mode.PATH_FOLLOWING
                logger.info("[MODE=RESTART] Updated Robot to Path Following.")
                return self._cmd_restart

            case Mode.LOCAL_AVOIDANCE:
                cmd = self._local_avoider.avoid(self._current_state, sensor_data)
                logger.info(f"[MODE=LOCAL_AVOIDANCE] Robot is in Local Avoidance. Cmd={cmd}")
                return cmd

            case Mode.PATH_FOLLOWING:
                step = self._path_follower.next(self._current_state, sensor_data.dt)
                if step:
                    cmd, goal_reached = step
                    if goal_reached:
                        self._mode = Mode.GOAL_REACHED
                        return self._cmd_goal_reached
                    logger.info(f"[MODE=PATH_FOLLOWING] Following Path, cmd={cmd}.")
                    return cmd

            case Mode.GOAL_REACHED:
                logger.info("[MODE=GOAL_REACHED] Goal Reached, Task Concluded.")
                return self._cmd_goal_reached

            case Mode.ERROR:
                logger.error("[MODE=ERROR] Unexpected Error occured.")
                return self._cmd_error

        logger.error("Unable to match Mode")
        return self._cmd_error
