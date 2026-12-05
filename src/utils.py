from typing import Any

import cv2
import numpy as np

from src.config import CONFIG
from src.data_types import ArucoTag, Command, Point, SensorData, State

# Coordinate frames
#  - Control frame (pose estimator, path follower, camera poses, path waypoints):
#    (x, y) in cm from the map's inner top-left corner, x = east (right), y = south (down),
#    heading in degrees, 0 = north, clockwise positive, range (-180, 180].
#  - Grid frame (path planner, Map.start_state / Map.goal_state): padded cell indices (row, col).


def cm_to_cell(position: Point, cell_resolution: float) -> tuple[float, float]:
    """
    Control frame (x, y) cm -> continuous padded grid coordinates (row, col). floor() gives the cell index.
    """
    x, y = position
    return y / cell_resolution + CONFIG.map.padding_cells, x / cell_resolution + CONFIG.map.padding_cells


def cm_to_cell_index(position: Point, cell_resolution: float, dimensions: tuple[int, int]) -> tuple[int, int]:
    """
    Control frame (x, y) cm -> padded grid cell index (row, col), clipped to the grid.
    """
    row, col = cm_to_cell(position, cell_resolution)
    rows, cols = dimensions
    return int(np.clip(np.floor(row), 0, rows - 1)), int(np.clip(np.floor(col), 0, cols - 1))


def cell_to_cm(cell: Point, cell_resolution: float) -> Point:
    """
    Padded grid cell index (row, col) -> control frame (x, y) cm of the cell centre.
    """
    row, col = cell
    return (
        (col - CONFIG.map.padding_cells + 0.5) * cell_resolution,
        (row - CONFIG.map.padding_cells + 0.5) * cell_resolution,
    )


# built once: constructing the detector on every call is wasted work in the frame loop
_ARUCO_DETECTOR = cv2.aruco.ArucoDetector(
    cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_50), cv2.aruco.DetectorParameters()
)


def get_aruco_tag(image: np.ndarray, tag_ids: list[int]) -> tuple[list[ArucoTag], Any, Any] | None:
    """
    Given a aruco tag_id, return information on the tag's state (position, heading).
    Useful to get information on Robot's actual position.
    """
    tags, ids, _ = _ARUCO_DETECTOR.detectMarkers(image)
    if ids is None:
        return None

    target_set = set(tag_ids)

    target_map = {int(tag_id): tag for tag_id, tag in zip(ids.flatten(), tags, strict=False) if int(tag_id) in target_set}

    output: list[ArucoTag] = []

    for tid, tag in target_map.items():
        pts = tag[0]
        tl, tr, br, bl = pts
        centroid = pts.mean(axis=0)

        # Forward vector of the tag points from bottom-left to top-left
        dx = float(tl[0] - bl[0])
        dy = float(tl[1] - bl[1])

        # 0 deg at North (dy < 0, dx = 0), +90 deg at East (dx > 0, dy = 0), (-180, 180]
        heading_rad = np.arctan2(dx, -dy)
        heading_deg = float(np.degrees(heading_rad))

        output.append(
            ArucoTag(
                tid=tid,
                top_left_corner_pos=(float(tl[0]), float(tl[1])),
                top_right_corner_pos=(float(tr[0]), float(tr[1])),
                bottom_left_corner_pos=(float(bl[0]), float(bl[1])),
                bottom_right_corner_pos=(float(br[0]), float(br[1])),
                state=State(
                    position=(float(centroid[0]), float(centroid[1])),
                    heading=heading_deg,
                ),
            )
        )

    return output, tags, ids


def wrap_angle(a: np.ndarray) -> np.ndarray:
    """Wrap angles in degrees to (-180, 180]."""
    return 180.0 - (180.0 - a) % 360.0


def angle_clamp(a: float) -> float:
    """
    Given an angle a, make sure that it is properly formatted to the angle range we expect
    """
    if a > 180.0:
        return (a % 360.0) - 360.0
    elif a <= -180:
        return (a % -360.0) + 360.0
    else:
        return a


def angle_diff(a: float, b: float) -> float:
    """
    Find the angle from a to b (degrees), where clockwise is positive.
    Wrapped to stay in the range (-180, 180]
    """
    delta = b - a
    return angle_clamp(delta)


def read_sensor_data(node, robot_pose_from_camera: State, dt: float) -> SensorData:
    """Collect Thymio onboard sensors and overhead camera ArUco pose into SensorData."""

    return SensorData(
        prox_horizontal=list(node.v.prox.horizontal),
        prox_ground=list(node.v.prox.ground.delta),
        motor_speeds=[
            int(node.v.motor.left.speed),
            int(node.v.motor.right.speed),
        ],
        dt=dt,
        pose_from_camera=robot_pose_from_camera,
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
