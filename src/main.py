import asyncio
import sys

import cv2
import numpy as np
import visualizer
from data_types import Command, Map, Path, State
from local_avoidance import LocalAvoider
from loguru import logger
from map_handler import MapHandler
from path_following import PathFollower
from path_planning import PathPlanner
from pose_estimation import PoseEstimator
from state_machine import StateMachine
from tdmclient import ClientAsync
from utils import apply_command

DEBUG = False
CAMERA_INDEX = 1
MAP_TAG_IDS = [0, 1, 2, 3]
ROBOT_TAG_ID = 4
MAP_CELL_RESOLUTION = 2
MAP_CELL_WIDTH = 100
MAP_CELL_HEIGHT = 60
MAP_DILATION_MARGIN = 2
PATH_PRUNE = True
PATH_LOOKAHEAD_DISTANCE = 7


async def setup_logger():
    """
    Setup logger configuration so that it outputs "DEBUG" level logs depending on the DEBUG flag
    """
    logger.remove()
    logger.add(sys.stderr, level="DEBUG" if DEBUG else "INFO")


async def wait_for_available_node(client, timeout=15):
    """
    Ensures Robot is active and accepting connections, once active returns the node.
    """
    for _ in range(int(timeout / 0.2)):
        for n in client.nodes:
            if n.status == 2:  # available
                return n
        await client.sleep(0.2)
    raise TimeoutError("No available Thymio found")


async def setup_robot():
    """
    Setup robot with custom event and actuation datatype configuration.
    """
    client = ClientAsync()
    node = await wait_for_available_node(client)
    await node.lock()
    await node.register_events([("actuate", 5)])  # register custom event

    robot_listener_program = """
    onevent actuate
        motor.left.target = event.args[0]
        motor.right.target = event.args[1]
        leds.top = [event.args[2], event.args[3], event.args[4]]
    """

    compile_err = await node.compile(robot_listener_program)
    if compile_err is not None:
        logger.error(f"Failed to compile Thymio listener program: {compile_err}")
    await node.run()

    # Wait once for sensor variables to populate on node.v
    await node.wait_for_variables(
        {
            "prox.horizontal",
            "prox.ground.delta",
            "motor.left.speed",
            "motor.right.speed",
        }
    )
    logger.info("Thymio connected and ready.")

    return client, node


async def offline_loop(
    map_handler: MapHandler, undistorted_frame: np.ndarray, path_planner: PathPlanner
) -> tuple[Map, Path] | None:
    """
    Generate the Map and Path for the robot.
    """
    map = map_handler.generate(
        cell_resolution=MAP_CELL_RESOLUTION,
        map_width=MAP_CELL_WIDTH,
        map_height=MAP_CELL_HEIGHT,
        frame=undistorted_frame,
        dilation_margin=MAP_DILATION_MARGIN,
    )
    if map is None:
        return None
    logger.info("Map Generated.")

    path, explored, op_count = path_planner.plan(map=map, prune=PATH_PRUNE, lookahead_distance=PATH_LOOKAHEAD_DISTANCE)
    if path is None:
        return None

    logger.info(f"Path Generated, Explored={len(explored)} cells, and Cost={op_count}. Path={path}")
    return map, path


async def visualise(
    map_handler: MapHandler,
    path_planner: PathPlanner,
    undistorted_frame: np.ndarray,
    robot_state: State | None = None,
    map: Map | None = None,
    path: Path | None = None,
) -> None:
    """
    View the diagram in a boxed display, rendering the map, camera feed and particle estimation.
    """
    map_image: np.ndarray | None = None

    if map is not None and path is not None:
        map_image = path_planner.display(map=map, path=path, base=map_handler.display(robot_state=robot_state))

    image = visualizer.render(
        camera_frame=map_handler.annotate_tags(undistorted_frame),
        warped_frame=map_handler.warp(undistorted_frame),
        map_image=map_image,
        particles_image=None,
        status="m: map + plan | q: quit",
    )
    visualizer.show(image)


async def main():
    """
    Main loop handling robot application.
    """
    await setup_logger()
    client, node = await setup_robot()
    cam = cv2.VideoCapture(CAMERA_INDEX)

    map_handler: MapHandler = MapHandler(map_tag_ids=MAP_TAG_IDS, robot_tag_id=ROBOT_TAG_ID)
    path_planner: PathPlanner = PathPlanner()
    path_follower: PathFollower = PathFollower()
    local_avoider: LocalAvoider = LocalAvoider()
    pose_estimator: PoseEstimator | None = None
    state_machine: StateMachine | None = None

    map: Map | None = None
    path: Path | None = None
    robot_state: State | None = None
    undistorted_frame: np.ndarray | None = None

    try:
        while True:
            # read camera frames in a loop, check if can read camera
            check, frame = cam.read()
            if not check:
                raise Exception("Issue while reading camera frame. Exiting...")

            # undistort the map with the camera calibration matrix
            undistorted_frame = map_handler.undistort(frame)

            # run the visualizer which renders camera fram
            await visualise(
                map_handler=map_handler,
                path_planner=path_planner,
                map=map,
                path=path,
                robot_state=robot_state,
                undistorted_frame=undistorted_frame,
            )

            # setup keystroke check
            key = cv2.waitKey(1) & 0xFF

            # when 'm' is pressed run the offline map generation and path planning loop
            if key == ord("m"):
                await offline_loop(map_handler=map_handler, undistorted_frame=undistorted_frame, path_planner=path_planner)

            # here we run the online loop, assuming we have both map and path
            if map is not None and path is not None:
                # get state of robot and setup pose estimator
                robot_state = map_handler.get_robot_state(robot_tag_id=ROBOT_TAG_ID, frame=undistorted_frame)
                if not robot_state:
                    raise Exception("Unable to get Robot's Pose.")
                pose_estimator = PoseEstimator(init_state=robot_state)

                # if state machine not created yet, create it
                state_machine = StateMachine(
                    map=map,
                    map_handler=map_handler,
                    path_planner=path_planner,
                    pose_estimator=pose_estimator,
                    path_follower=path_follower,
                    local_avoider=local_avoider,
                )

                # TODO: Add actual Sensor data aquisition using utils.py and step() in State Machine
                _ = state_machine.mode()

            # when 'q' pressed quit the loop
            if key == ord("q"):
                break

    finally:
        await apply_command(node, Command(0, 0, (0, 0, 0)))
        cam.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    asyncio.run(main())
