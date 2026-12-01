from config import CONFIG, LocalAvoidanceConfig
from data_types import Command, SensorData


class LocalAvoider:
    """
    Local Avoider Module, used for contouring random obstacles that fall in its path.
    """

    def __init__(self, cfg: LocalAvoidanceConfig = CONFIG.local_avoidance) -> None:
        """
        Instantiate all required variables.
        """
        self._cfg = cfg
        self._debug = cfg.debug

        self._forward_duration = cfg.forward_duration
        self._forward_remaining = 0.0
        self._phase = 0
        self._side = 0

    def should_activate(self, data: SensorData) -> bool:
        """
        Returns true if avoidance should be active, and false if no longer necessary
        """

        if (
            data.prox_horizontal[0] > 0
            or data.prox_horizontal[1] > 0
            or data.prox_horizontal[2] > 0
            or data.prox_horizontal[3] > 0
            or data.prox_horizontal[4] > 0
        ):
            self._forward_remaining = self._forward_duration

            return True

        elif self._forward_remaining > 0:
            return True

        else:
            return False

    def avoid(self, current_state, data: SensorData) -> Command:
        """
        Function is responsible of issuing command given current State and Sensor Readings.
        """
        command = Command()

        if self._phase == 0:
            if (
                data.prox_horizontal[0] > self._cfg.trigger_threshold
                or data.prox_horizontal[1] > self._cfg.trigger_threshold
                or data.prox_horizontal[2] > self._cfg.trigger_threshold
                or data.prox_horizontal[3] > self._cfg.trigger_threshold
                or data.prox_horizontal[4] > self._cfg.trigger_threshold
            ):
                if data.prox_horizontal[4] > data.prox_horizontal[0]:
                    self._side = 4

                else:
                    self._side = 0

                self._phase = 1

        if self._phase == 1:
            if (
                data.prox_horizontal[0] >= self._cfg.reverse_thresholds[0]
                or data.prox_horizontal[1] >= self._cfg.reverse_thresholds[1]
                or data.prox_horizontal[2] >= self._cfg.reverse_thresholds[2]
                or data.prox_horizontal[3] >= self._cfg.reverse_thresholds[3]
                or data.prox_horizontal[4] >= self._cfg.reverse_thresholds[4]
            ):
                command.motor_left_speed = self._cfg.reverse_speed
                command.motor_right_speed = self._cfg.reverse_speed

                return command

            else:
                self._phase = 2

        if self._phase == 2:
            if data.prox_horizontal[self._side] != 0:
                if self._side == 4:
                    command.motor_left_speed = -self._cfg.turn_speed
                    command.motor_right_speed = self._cfg.turn_speed

                else:
                    command.motor_left_speed = self._cfg.turn_speed
                    command.motor_right_speed = -self._cfg.turn_speed

                return command

            else:
                self._phase = 0
                self._forward_remaining = self._forward_duration

        if (
            data.prox_horizontal[0] > 0
            or data.prox_horizontal[1] > 0
            or data.prox_horizontal[2] > 0
            or data.prox_horizontal[3] > 0
            or data.prox_horizontal[4] > 0
        ):
            w_l = self._cfg.w_l
            w_r = self._cfg.w_r

            sensor_scale = self._cfg.sensor_scale

            y = [data.motor_speeds[0], data.motor_speeds[1]]
            x = [0, 0, 0, 0, 0]

            for i in range(len(x)):
                x[i] = data.prox_horizontal[i] // sensor_scale

                y[0] = y[0] + x[i] * w_l[i]
                y[1] = y[1] + x[i] * w_r[i]

            command.motor_left_speed = y[0]
            command.motor_right_speed = y[1]

        elif self._forward_remaining > 0:
            command.motor_left_speed = self._cfg.forward_speed
            command.motor_right_speed = self._cfg.forward_speed

            self._forward_remaining -= data.dt

        return command
