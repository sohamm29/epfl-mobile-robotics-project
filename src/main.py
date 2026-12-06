import asyncio
import sys
import time

import cv2
import numpy as np
import visualizer
from loguru import logger
from tdmclient import ClientAsync

from src.config import CONFIG
from src.data_types import Command, Map, Mode, Path, State
from src.local_avoidance import LocalAvoider
from src.map_handler import MapHandler
from src.path_following import PathFollower
from src.path_planning import PathPlanner
from src.pose_estimation import PoseEstimator
from src.state_machine import StateMachine
from src.utils import apply_command, read_sensor_data


async def setup_logger():
    """
    Setup logger configuration so that it outputs "DEBUG" level logs depending on the DEBUG flag
    """
    logger.remove()
    logger.add(sys.stderr, level="DEBUG" if CONFIG.runtime.debug else "INFO")


async def wait_for_available_node(client, timeout: float = CONFIG.runtime.node_timeout):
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

    # our camera refreshes at 10hz, i.e. each 0.1s, if our entire loop is slower than this,
    # then by the time we get the next frame it will be stored in buffer, which will introduce
    # a apparent lag in our system, for this we change the client default sleep, which is originally 0.1s
    # to 0.02 s to allow whole pipeline execution before new frame arrives.

    try:
        client = ClientAsync()
        client.DEFAULT_SLEEP = CONFIG.runtime.tdm_default_sleep
    except Exception:
        return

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
        frame=undistorted_frame,
        cell_resolution=CONFIG.map.cell_resolution,
        map_width=CONFIG.map.width,
        map_height=CONFIG.map.height,
        dilation_margin=CONFIG.map.dilation_margin,
    )
    if map is None:
        return None
    logger.info("Map Generated.")

    path, explored, op_count = path_planner.plan(
        map=map, prune=CONFIG.path_planning.prune, max_prune_dist=CONFIG.path_planning.max_prune_dist
    )
    if path is None:
        return None

    logger.info(f"Path Generated, Explored={len(explored)} cells, and Cost={op_count}. Path={path}")
    return map, path


async def visualise(
    map_handler: MapHandler,
    path_planner: PathPlanner,
    undistorted_frame: np.ndarray,
    pose_estimator: PoseEstimator | None = None,
    robot_state: State | None = None,
    map: Map | None = None,
    path: Path | None = None,
    warped_frame: np.ndarray | None = None,
) -> None:
    """
    View the diagram in a boxed display, rendering the map, camera feed and particle estimation.
    """
    map_image: np.ndarray | None = None

    if map is not None and path is not None:
        map_image = path_planner.display(map=map, path=path, base=map_handler.display(robot_state=robot_state))

    image = visualizer.render(
        camera_frame=map_handler.annotate_tags(undistorted_frame),
        warped_frame=warped_frame,
        map_image=map_image,
        particles_image=pose_estimator.display() if pose_estimator is not None else None,
        status="m: map + plan | q: quit",
    )
    visualizer.show(image)


async def main():
    """
    Main loop handling robot application.
    """
    await setup_logger()
    robot = await setup_robot()

    if robot is None:
        logger.error("Thymio Connection Refused, are you sure Thymio is connected and discoverable?")
        return

    client, node = robot

    cam = cv2.VideoCapture(CONFIG.runtime.camera_index)#, cv2.CAP_V4L2)
=======
    cam = cv2.VideoCapture(CONFIG.runtime.camera_index, cv2.CAP_V4L2)
    # cam = cv2.VideoCapture(CONFIG.runtime.camera_index)
>>>>>>> ac64e93069eaf6c1d51319f933789af53237cfbd
    cam.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cam.set(cv2.CAP_PROP_FPS, 30)

    map_handler: MapHandler = MapHandler(CONFIG.map)
    path_planner: PathPlanner = PathPlanner(CONFIG.path_planning)
    path_follower: PathFollower = PathFollower(CONFIG.path_following)
    local_avoider: LocalAvoider = LocalAvoider(CONFIG.local_avoidance)
    pose_estimator: PoseEstimator | None = None
    state_machine: StateMachine | None = None

    map: Map | None = None
    path: Path | None = None
    robot_state: State | None = None
    undistorted_frame: np.ndarray | None = None
    last_step_time: float | None = None

    try:
        frame_idx = 0
        while True:
            t_loop_start = time.perf_counter()

            # read camera frames in a loop, check if can read camera
            check, frame = cam.read()
            if not check:
                logger.error("Issue while reading camera frame. Retry...")
                return

            # undistort the map with the camera calibration matrix, and warp with april tag locations
            undistorted_frame = map_handler.undistort(frame)
            warped_frame = map_handler.warp(undistorted_frame)
            # undistorted_frame = frame

            # camera pose of the robot
            camera_state: State | None = None
            if map is not None:
                camera_state = map_handler.get_robot_state(
                    robot_tag_id=CONFIG.map.robot_tag_id,
                    frame=undistorted_frame,
                )
                robot_state = camera_state

            # run the visualizer which renders camera frame
            t0 = time.perf_counter()
            await visualise(
                map_handler=map_handler,
                path_planner=path_planner,
                pose_estimator=pose_estimator,
                map=map,
                path=path,
                robot_state=robot_state,
                undistorted_frame=undistorted_frame,
                warped_frame=warped_frame,
            )
            t_vis = time.perf_counter() - t0

            # setup keystroke check
            key = cv2.waitKey(1) & 0xFF

            # when 'q' pressed quit the loop
            if key == ord("q"):
                break

            # when 'm' is pressed run the offline map generation and path planning loop
            t_offline = 0.0
            if key == ord("m"):
                t0 = time.perf_counter()
                result = await offline_loop(
                    map_handler=map_handler, undistorted_frame=undistorted_frame, path_planner=path_planner
                )
                t_offline = time.perf_counter() - t0
                if result is None:
                    logger.warning("Map generation / path planning failed, press 'm' to retry.")
                else:
                    map, path = result
                    # (re)build the online pipeline on the next iteration with the new map/path
                    state_machine = None
                    pose_estimator = None
                    last_step_time = None
                continue

            # online loop: needs both map and path
            if map is None or path is None:
                await client.sleep(0)  # still let tdmclient process incoming messages
                t_total = time.perf_counter() - t_loop_start
                frame_idx += 1
                if frame_idx % 10 == 0 or t_total > 0.05:
                    logger.debug(
                        f"[TIMING #{frame_idx} pre-map] total={t_total*1000:.1f}ms | "
                        f"vis={t_vis*1000:.1f}ms offline={t_offline*1000:.1f}"
                        f"(shape={frame.shape[1]}x{frame.shape[0]})"
                    )
                continue

            # blob fallback gives no heading: the filter can't use it, treat it as "no camera"
            if camera_state is not None and camera_state.heading is None:
                camera_state = None

            # lazily create pose estimator + state machine once we have a full camera pose
            if state_machine is None:
                if camera_state is None:
                    logger.warning("Waiting for robot ArUco tag to initialise the pose estimator...")
                    await client.sleep(0)
                    continue
                pose_estimator = PoseEstimator(init_state=camera_state, cfg=CONFIG)
                path_follower.setup(path)
                state_machine = StateMachine(
                    map=map,
                    path=path,
                    map_handler=map_handler,
                    path_planner=path_planner,
                    pose_estimator=pose_estimator,
                    path_follower=path_follower,
                    local_avoider=local_avoider,
                    prune=CONFIG.path_planning.prune,
                    max_prune_dist=CONFIG.path_planning.max_prune_dist,
                    cfg=CONFIG,
                )
                last_step_time = time.perf_counter()
                continue

            if state_machine.mode in (Mode.GOAL_REACHED, Mode.ERROR):
                await apply_command(node, Command(0, 0, (0, 0, 0)))
                await client.sleep(0)
                continue

            # dt = real elapsed time since the previous step (monotonic clock), clamped so a stall
            # (e.g. slow frame, map regen) doesn't make odometry teleport the particles
            now = time.perf_counter()
            dt = min(now - last_step_time, CONFIG.runtime.max_dt)
            last_step_time = now

            t0 = time.perf_counter()
            sensor_data = read_sensor_data(node=node, robot_pose_from_camera=camera_state, dt=dt)
            cmd = state_machine.step(sensor_data)
            path = state_machine.get_path()
            t_sm = time.perf_counter() - t0

            t0 = time.perf_counter()
            await apply_command(node=node, cmd=cmd)
            t_cmd = time.perf_counter() - t0

            # yield to tdmclient so node.v (prox, motor speeds) gets refreshed
            t0 = time.perf_counter()
            await client.sleep(CONFIG.runtime.loop_sleep)
            t_sleep = time.perf_counter() - t0

            t_total = time.perf_counter() - t_loop_start
            frame_idx += 1
            if frame_idx % 10 == 0 or t_total > 0.05:
                logger.debug(
                    f"[TIMING #{frame_idx} online] total={t_total*1000:.1f}ms | "
                    f"sm={t_sm*1000:.1f}ms cmd={t_cmd*1000:.1f}ms sleep={t_sleep*1000:.1f}ms"
                )

    finally:
        await apply_command(node, Command(0, 0, (0, 0, 0)))
        cam.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    asyncio.run(main())
