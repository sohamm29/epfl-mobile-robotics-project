import asyncio
import sys

import cv2
from local_avoidance import LocalAvoider
from path_following_pid import PIDController
from pose_estimation import PoseEstimator
from state_machine import StateMachine
import visualizer
from data_types import Command, Map, Path, State
from loguru import logger
from map_handler import MapHandler
from path_planning import PathPlanner
from tdmclient import ClientAsync
from utils_online import apply_command, read_sensor_data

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


def setup_logger():
    """
    Setup logger configuration so that it outputs "DEBUG" level logs depending on the DEBUG flag
    """
    logger.remove()
    logger.add(sys.stderr, level="DEBUG" if DEBUG else "INFO")


async def wait_for_available_node(client, timeout=15):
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
    # node = await client.wait_for_node()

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


async def main():
    """
    Main loop handling robot application.
    """
    # setup logger and robot client
    setup_logger()
    client, node = await setup_robot()
    cam = cv2.VideoCapture(CAMERA_INDEX)

    map_handler = MapHandler(map_tag_ids=MAP_TAG_IDS, robot_tag_id=ROBOT_TAG_ID)
    path_planner = PathPlanner()
    map: Map | None = None
    path: Path | None = None
    robot_state: State | None = None

    try:
        while True:
            check, frame = cam.read()
            if not check:
                raise Exception("Issue while reading camera frame. Exiting...")
            undistort_frame = map_handler.undistort(frame)

            warped = None
            map_image = None
            particles_image = None
            key = cv2.waitKey(1) & 0xFF

            if map is not None:
                warped = map_handler.warp(undistort_frame)
                robot_state = map_handler.get_robot_state(robot_tag_id=ROBOT_TAG_ID, frame=undistort_frame)
                map_image = path_planner.display(map=map, path=path, base=map_handler.display(robot_state=robot_state))

            image = visualizer.render(
                camera_frame=map_handler.annotate_tags(undistort_frame),
                warped_frame=warped,
                map_image=map_image,
                particles_image=particles_image,
                status="m: map + plan | d: drive | q: quit",
            )
            visualizer.show(image)

            if key == ord("m"):
                # offline step: Map Generation, then Global Path Planning
                map = map_handler.generate(
                    cell_resolution=MAP_CELL_RESOLUTION,
                    map_width=MAP_CELL_WIDTH,
                    map_height=MAP_CELL_HEIGHT,
                    frame=undistort_frame,
                    dilation_margin=MAP_DILATION_MARGIN,
                )
                if map is None:
                    logger.error("Map was not generated correctly. Press 'm' to retry.")
                    continue
                logger.info("Map Generated.")

                path, explored, op_count = path_planner.plan(
                    map=map, prune=PATH_PRUNE, lookahead_distance=PATH_LOOKAHEAD_DISTANCE
                )
                if path is None:
                    logger.error("Path was not generated correctly. Press 'm' to retry.")
                    continue
                logger.info(f"Path Generated, Explored={len(explored)} cells, and Cost={op_count}. Path={path}")

            if key == ord("d"):

                if map is None:
                    
                state_machine = StateMachine(
                    map=map,
                    map_handler=map_handler,
                    path_planner=path_planner,
                    pose_estimator=PoseEstimator(),
                    path_follower=PIDController(),
                    local_avoider=LocalAvoider()
                )

            if key == ord("q"):
                break
            # 5. Let tdmclient process incoming messages (keeps node.v sensor values fresh)
            await client.sleep(0.01)
    finally:
        await apply_command(node, Command(0, 0, (0, 0, 0)))
        cam.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    asyncio.run(main())
