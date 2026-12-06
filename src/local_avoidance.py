from loguru import logger

from src.config import CONFIG, LocalAvoidanceConfig
from src.data_types import AvoidanceStages, Command, ObstacleSide, SensorData, State


class LocalAvoider:
    """
    Local Avoider Module, used for contouring random obstacles that fall in its path.
    """

    def __init__(self, cfg: LocalAvoidanceConfig = CONFIG.local_avoidance) -> None:
        """
        Instantiate all required variables.
        """
        self._cfg = cfg
        self._go_forward_duration = cfg.go_forward_duration
        self._num_forward_sensors = cfg.num_forward_sensors
        self._go_forward_remaining_dt = 0.0
        self._phase = AvoidanceStages.IDLE
        self._side = ObstacleSide.NONE

    def _detect_proximity_with_threshold(self, prox_horizontal: list[int], thresholds: list[int]) -> bool | None:
        """
        Returns true if prox_horizontal detected values greater than respective threshold per sensor.
        """

        frontal_sensors = prox_horizontal[0 : self._num_forward_sensors]

        if len(frontal_sensors) != len(thresholds):
            logger.error(f"Threshold size = {len(thresholds)} is different to Num of Frontal Sensors = {len(frontal_sensors)}")
            return None

        triggered = [x > y for x, y in zip(frontal_sensors, thresholds, strict=False)]
        logger.debug(f"Triggered={triggered}")
        return any(triggered)

    def should_activate(self, data: SensorData) -> bool:
        """
        Returns true if avoidance should be active, and false if no longer necessary
        """

        if self._phase != AvoidanceStages.IDLE:
            return True

        if self._detect_proximity_with_threshold(
            prox_horizontal=data.prox_horizontal, thresholds=self._cfg.thresholds_activation
        ):
            self._go_forward_remaining_dt = self._go_forward_duration
            return True

        return self._go_forward_remaining_dt > 0

    def avoid(self, current_state: State, data: SensorData) -> Command:
        """
        Function is responsible of issuing command given current State and Sensor Readings.
        """
        command = Command()
        frontal_sensors = data.prox_horizontal[0 : self._cfg.num_forward_sensors]

        # if robot is too close to the obstacle, it will transition to reversing
        if self._phase == AvoidanceStages.IDLE:
            if self._detect_proximity_with_threshold(prox_horizontal=frontal_sensors, thresholds=self._cfg.thresholds_trigger):
                self._side = ObstacleSide.RIGHT if frontal_sensors[4] > frontal_sensors[0] else ObstacleSide.LEFT
                self._phase = AvoidanceStages.REVERSING

        # if in reversing make robot go back, and then transition to turning
        if self._phase == AvoidanceStages.REVERSING:
            if self._detect_proximity_with_threshold(prox_horizontal=frontal_sensors, thresholds=self._cfg.thresholds_reverse):
                command.motor_left_speed = self._cfg.reverse_speed
                command.motor_right_speed = self._cfg.reverse_speed
                return command
            else:
                self._phase = AvoidanceStages.TURNING

        # using information on which side of the obstacle the robot is, give it specific turning instructions
        if self._phase == AvoidanceStages.TURNING:
            if frontal_sensors[self._side] != 0:
                direction = -1 if self._side == ObstacleSide.RIGHT else 1
                command.motor_left_speed = direction * self._cfg.turn_speed
                command.motor_right_speed = -direction * self._cfg.turn_speed
                return command

            self._phase = AvoidanceStages.IDLE
            self._go_forward_remaining_dt = self._go_forward_duration


        # gentle, scale based avoidance
        if self._detect_proximity_with_threshold(
            prox_horizontal=data.prox_horizontal, thresholds=self._cfg.thresholds_activation
        ):
            y_l, y_r = data.motor_speeds[0], data.motor_speeds[1]
            scale = self._cfg.sensor_scale

            for val, w_l, w_r in zip(frontal_sensors, self._cfg.w_l, self._cfg.w_r, strict=False):
                scaled = val // scale
                y_l = self._cfg.turn_speed + scaled * w_l
                y_r = self._cfg.turn_speed + scaled * w_r

            command.motor_left_speed = y_l
            command.motor_right_speed = y_r
            self._go_forward_remaining_dt = 1
        # Post-avoidance forward clear timer
        elif self._go_forward_remaining_dt > 0:
            command.motor_left_speed = self._cfg.forward_speed
            command.motor_right_speed = self._cfg.forward_speed
            self._go_forward_remaining_dt = max(0.0, self._go_forward_remaining_dt - data.dt)


        return command
