import cv2
from data_types import Command, SensorData
from map_handler import MapHandler


def read_sensor_data(node, robot_tag_id: int, map_generator: MapHandler, cam: cv2.VideoCapture, dt: float) -> SensorData:
    """Collect Thymio onboard sensors and overhead camera ArUco pose into SensorData."""
    ok, frame = cam.read()
    pose_from_camera = map_generator.get_robot_state(frame=frame, robot_tag_id=robot_tag_id) if ok else None

    return SensorData(
        prox_horizontal=list(node.v.prox.horizontal),
        prox_ground=list(node.v.prox.ground.delta),
        motor_speeds=[
            int(node.v.motor.left.speed),
            int(node.v.motor.right.speed),
        ],
        dt=dt,
        pose_from_camera=pose_from_camera,
    )


async def apply_command(node, cmd: Command) -> None:
    """Convert a Command dataclass into an event sent to the Thymio."""
    r, g, b = cmd.leds_top
    await node.send_events(
        {
            "actuate": [
                int(cmd.motor_left_speed),
                int(cmd.motor_right_speed),
                int(r),
                int(g),
                int(b),
            ]
        }
    )
