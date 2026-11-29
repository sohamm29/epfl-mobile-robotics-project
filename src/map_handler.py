from pathlib import Path

import cv2
import numpy as np
from data_types import Map, Point, State
from loguru import logger
from map_camera_calibrator import MapCameraCalibrator
from utils import get_aruco_tag
from visualizer import GOAL_COLOR, ROBOT_COLOR, START_COLOR, draw_pose, grid_to_image, to_px

SPACEBAR_KEY_VAL = 32
PX_PER_CELL = 20
OBSTACLE_DETECTION_NOISE_THRESHOLD = 50
DILATION_DECAY_RATE = 0.4
OBSTACLE_WEIGHT = 10
TREE_HSV_LOW = np.array([90, 60, 50])
TREE_HSV_HIGH = np.array([130, 100, 100])
FIRE_HSV_LOW = np.array([0, 25, 60])
FIRE_HSV_HIGH = np.array([50, 255, 255])
ROBOT_HSV_LOW = np.array([0, 0, 200])
ROBOT_HSV_HIGH = np.array([179, 55, 255])

CONFIG_PATH = Path(__file__).with_name("config.yaml")


class MapHandler:
    def __init__(self, map_tag_ids: list[int], robot_tag_id: int):
        """
        Function called on class instantiation, i.e. with a = MapHandler().
        Also handles the interaction with the camera, and image processing.

        Args:
         - robot_tag_id (int): ArUco tag ID mounted on the Thymio robot.
         - map_tag_ids (list[int]): ArUco tag ID's for map delimitation.
        """
        self._map_tag_ids = map_tag_ids
        self._robot_tag_id = robot_tag_id
        self._map: Map = Map()
        self._transform_matrix: np.ndarray | None = None
        self._warped_size: tuple[int, int] = (0, 0)
        self._dilation_mask: np.ndarray | None = None
        self._dilation_margin: int = 0

        detector_params = cv2.aruco.DetectorParameters()
        detector_params.markerBorderBits = 1
        self._detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_50), detector_params)

        cam_matrix, dist_coeff, w, h = MapCameraCalibrator().load_calibration()
        new_cam_matrix, roi = cv2.getOptimalNewCameraMatrix(cam_matrix, dist_coeff, (w, h), alpha=0)
        self._cam_map1, self._cam_map2 = cv2.initUndistortRectifyMap(
            cam_matrix, dist_coeff, None, new_cam_matrix, (w, h), cv2.CV_16SC2
        )

    def _locate_aruco_tags(self, image: np.ndarray) -> list[Point]:
        """
        Within the image, locate the 4 corner aruco tags to get orientation,
        and spacing details of the map.
        """
        detected_tags = get_aruco_tag(image=image, tag_ids=self._map_tag_ids)

        if not detected_tags:
            logger.error(f"Unable to detect Map tags given= {self._map_tag_ids}")
            return []

        if len(detected_tags) < 4:
            logger.error(f"Detected tags ({[elem.tid for elem in detected_tags]}) less than 4 = {len(detected_tags)}")
            return []

        tags = {tag.tid: tag for tag in detected_tags}
        if not all(i in tags for i in range(4)):
            return []

        # Inner map corner of tag i (0:TL, 1:TR, 2:BR, 3:BL)
        return [
            tags[0].bottom_right_corner_pos,
            tags[1].bottom_left_corner_pos,
            tags[2].top_left_corner_pos,
            tags[3].top_right_corner_pos,
        ]

    def _preprocess_image(self, image: np.ndarray, aruco_tags_loc: list[Point]) -> np.ndarray:
        """
        Returns an image that is already warped, cropped to the map ROI, and blurred.
        """
        rows, cols = self._map.dimensions
        out_w, out_h = cols * PX_PER_CELL, rows * PX_PER_CELL
        self._warped_size = (out_w, out_h)
        src = np.array(aruco_tags_loc, dtype=np.float32)
        dst = np.array([[0, 0], [out_w, 0], [out_w, out_h], [0, out_h]], dtype=np.float32)

        self._transform_matrix = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(image, self._transform_matrix, (out_w, out_h))
        return cv2.GaussianBlur(warped, (5, 5), 0)

    def _generate_grid(
        self,
        map_width: float,
        map_height: float,
        cell_resolution: int = 5,
    ) -> None:
        """
        Given the desired resolution (in centimetres), build the grid layout.
        """
        cols = int(map_width // cell_resolution)
        rows = int(map_height // cell_resolution)
        self._map.cell_resolution = cell_resolution
        self._map.dimensions = (rows, cols)
        self._map.grid = np.zeros(self._map.dimensions, dtype=float)

    def _find_blob_center(
        self,
        image: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
    ) -> Point:
        """
        Locate the center of the largest color blob within the HSV range
        [lower, upper] and return its corresponding (row, col) grid cell.

        Args:
         - image (np.ndarray): Warped BGR map image.
         - lower (np.ndarray): Min (Hue, Saturation, Value) threshold
                                         (H: 0-179, S: 0-255, V: 0-255).
         - upper (np.ndarray): Max (Hue, Saturation, Value) threshold.
        """
        # Convert BGR to HSV to get brightness stability as BGR is affected more by lighting.
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, lower, upper)

        # Extract outer contours of all connected white regions in the mask
        # External as we do not care about inner holes
        # Chain approx so we can only keep a few points within straight segments
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return (0, 0)

        # Pick the largest blob by area and compute its image moments
        # (weighted sum of particle values to find mass center)
        largest_blob = max(contours, key=cv2.contourArea)
        m = cv2.moments(largest_blob)
        if m["m00"] == 0:
            return (0, 0)

        # Centroid in pixels: cx = m10 / m00, cy = m01 / m00, and convert to grid coord
        rows, cols = self._map.dimensions
        row = int(np.clip((m["m01"] / m["m00"]) // PX_PER_CELL, 0, rows - 1))
        col = int(np.clip((m["m10"] / m["m00"]) // PX_PER_CELL, 0, cols - 1))
        return (row, col)

    def _detect_obstacles(
        self,
        image: np.ndarray,
        dilation_margin: int = 0,
    ) -> None:
        """
        Update the Grid cells with obstacle (trees, rocks) location and optional
        dilation margin (in number of grid cells).
        """
        if self._map.grid is None:
            return
        rows, cols = self._map.dimensions
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        raw_mask = cv2.inRange(hsv, TREE_HSV_LOW, TREE_HSV_HIGH)

        # mask is on original image, resize to col, rows and interpolate between 0 - 255, check
        # >threshold to avoid computer noise detecting false obstacles
        raw_grid = (cv2.resize(raw_mask, (cols, rows), interpolation=cv2.INTER_AREA) > OBSTACLE_DETECTION_NOISE_THRESHOLD).astype(
            np.uint8
        )

        # dilation, add a 1 near any cell that has a one
        self._dilation_margin = dilation_margin
        dilated_grid = raw_grid.astype(float) * OBSTACLE_WEIGHT

        if dilation_margin > 0:
            # distanceTransform measures distance to the nearest 0-pixel,
            # so invert raw_grid so obstacles = 0 and free space = 1
            free_space = (raw_grid == 0).astype(np.uint8)
            dist = cv2.distanceTransform(free_space, cv2.DIST_L2, 5)

            # Mask of cells strictly inside the dilation margin (excluding original obstacles)
            in_margin = (dist > 0) & (dist <= dilation_margin)

            # Exponential decay: tune decay_rate to control how fast the cost drops off
            decay_rate = DILATION_DECAY_RATE
            self._dilation_mask = np.zeros_like(dilated_grid)
            self._dilation_mask[in_margin] = OBSTACLE_WEIGHT * np.exp(-decay_rate * dist[in_margin])

            # Apply the exponential gradient to the grid
            dilated_grid[in_margin] = self._dilation_mask[in_margin]
        else:
            self._dilation_mask = np.zeros_like(dilated_grid)

        self._map.grid = dilated_grid

        if dilation_margin > 0:
            logger.debug(
                f"Obstacle dilation active: {dilation_margin} cell(s) "
                f"(+{int(np.sum(self._dilation_mask))} dilated grid cells)."
                f"Decay Factor = {DILATION_DECAY_RATE}"
            )

    def _detect_fire(self, image: np.ndarray) -> None:
        """
        Detect fire position within Map.
        Fire in HSV: red-orange Hue (0-15), high Saturation (160-255), Value (150-255).
        """
        image_warped = self.warp(image)
        if image_warped is None:
            logger.error("Unable to warp Image.")
            return

        pos = self._find_blob_center(image_warped, FIRE_HSV_LOW, FIRE_HSV_HIGH)
        self._map.goal_state = State(position=pos, heading=None)
        logger.info(f"Found Goal State= {pos}")

    def _detect_start(self, robot_tag_id: int, frame: np.ndarray) -> None:
        """
        Detect robot start position within Map.
        Falls back to white blob detection, calls public get_robot_state() during generate().
        """
        robot_state = self.get_robot_state(robot_tag_id=robot_tag_id, frame=frame)
        if not robot_state:
            logger.error("Unable to detect Roobt State.")
            return
        self._map.start_state = robot_state
        logger.info(f"Found Start State= {robot_state}")

    def _post_process_grid(self) -> None:
        """
        Add a boundary around Grid and update dimensions to match this change.
        """
        if self._map.grid is None:
            return

        # Pad 1 cell on all 4 sides with cost 1
        self._map.grid = np.pad(self._map.grid, pad_width=1, mode="constant", constant_values=OBSTACLE_WEIGHT)
        self._map.dimensions = self._map.grid.shape

        # Shift start, goal, and dilation mask by +1 to match padded coordinates
        sr, sc = self._map.start_state.position
        gr, gc = self._map.goal_state.position

        self._map.start_state = State(position=(sr + 1, sc + 1), heading=self._map.start_state.heading)
        self._map.goal_state = State(position=(gr + 1, gc + 1), heading=self._map.goal_state.heading)

        if self._dilation_mask is not None:
            # update dilation to match padding added to map
            self._dilation_mask = np.pad(self._dilation_mask, pad_width=1, mode="constant", constant_values=0)

    def display(self, robot_state: State | None = None, px_per_cell: int = 10) -> np.ndarray | None:
        """
        Return a BGR image of the occupancy grid (obstacles black, dilation grey),
        with start (blue), goal (red) and, if given, the robot pose (orange).
        Returns None if no map has been generated yet.
        """
        if self._map.grid is None:
            return None

        image = grid_to_image(self._map.grid, px_per_cell, OBSTACLE_WEIGHT)
        cv2.circle(image, to_px(*self._map.start_state.position, px_per_cell), 6, START_COLOR, -1)
        cv2.circle(image, to_px(*self._map.goal_state.position, px_per_cell), 6, GOAL_COLOR, -1)
        if robot_state is not None:
            draw_pose(image, to_px(*robot_state.position, px_per_cell), robot_state.heading, ROBOT_COLOR)
        return image

    def annotate_tags(self, frame: np.ndarray) -> np.ndarray:
        """Return a copy of the camera frame with all detected ArUco tags drawn on it."""
        image = frame.copy()
        corners, ids, _ = self._detector.detectMarkers(frame)
        logger.debug(f"Detected markers: {None if ids is None else ids.flatten().tolist()}")
        if ids is not None:
            cv2.aruco.drawDetectedMarkers(image, corners, ids)
        return image

    def undistort(self, frame: np.ndarray) -> np.ndarray:
        """
        Return the camera frame with lens distortion removed, determined through offline camera calibration.
        """
        return cv2.remap(frame, self._cam_map1, self._cam_map2, cv2.INTER_LINEAR)

    def warp(self, frame: np.ndarray) -> np.ndarray | None:
        """
        Return the top-down (warped) view of a camera frame, using the transform found in generate().
        Returns None if generate() has not been called successfully yet.
        """
        if self._transform_matrix is None or self._warped_size == (0, 0):
            return None
        return cv2.warpPerspective(frame, self._transform_matrix, self._warped_size)

    def get_robot_state(
        self,
        robot_tag_id: int,
        frame: np.ndarray,
    ) -> State | None:
        """
        Continuously locate the robot's ArUco tag from a new camera frame (or image_path)
        and return its State in padded grid coordinates (row, col) and heading (degrees).
        Returns None if the camera is covered or the tag is not visible.
        """
        warped = self.warp(frame)
        if warped is None:
            logger.error("Map perspective transform is not initialized. Call generate() first.")
            return None

        robot_tags = get_aruco_tag(image=warped, tag_ids=[robot_tag_id])

        if not robot_tags:
            pos = self._find_blob_center(frame, ROBOT_HSV_LOW, ROBOT_HSV_HIGH)
            logger.warning("No Robot Tag found. Resorting to White Blob Filtering")
            return State(position=pos, heading=None)

        px_x, px_y = robot_tags[0].state.position
        rows, cols = self._map.dimensions
        row = int(np.clip(px_y // PX_PER_CELL, 0, rows - 1))
        col = int(np.clip(px_x // PX_PER_CELL, 0, cols - 1))
        # Convert warped pixel coordinates to padded grid coordinates
        row = px_y / PX_PER_CELL
        col = px_x / PX_PER_CELL
        return State(position=(row, col), heading=robot_tags[0].state.heading)

    def generate(
        self,
        cell_resolution: int,
        map_width: float,
        map_height: float,
        frame: np.ndarray,
        dilation_margin: int = 0,
    ) -> Map | None:
        """
        Function to display map after generation.

        Args:
        - cell_resolution (int): Desired cell width/height (in cm)
        - map_width (float): Physical map width (in cm)
        - map_height (float): Physical map height (in cm)
        - dilation_margin (int): Obstacle dilation margin (in number of grid cells)
        - frame (np.ndarray): The image of the map from which we want to generate the map.
        """

        if frame is None:
            logger.error("None object passed for 'image_path'. Please ensure a valid object of type 'str' or 'Path' is passed.")
            return

        aruco_tags_loc = self._locate_aruco_tags(image=frame)
        logger.debug(aruco_tags_loc)
        if len(aruco_tags_loc) < 4:
            logger.error("Failed to detect all 4 ArUco markers.")
            return

        self._generate_grid(
            cell_resolution=cell_resolution,
            map_height=map_height,
            map_width=map_width,
        )

        preproc_and_warped_image = self._preprocess_image(image=frame, aruco_tags_loc=aruco_tags_loc)

        self._detect_obstacles(
            image=preproc_and_warped_image,
            dilation_margin=dilation_margin,
        )

        self._detect_fire(frame)
        self._detect_start(self._robot_tag_id, frame)
        self._post_process_grid()

        return self._map
