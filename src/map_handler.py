import cv2
import numpy as np
from data_types import Map, Point, State
from loguru import logger

from src.config import CONFIG, MapConfig
from src.map_camera_calibrator import MapCameraCalibrator
from src.utils import cm_to_cell, cm_to_cell_index, get_aruco_tag
from src.visualizer import draw_pose, grid_to_image, to_px


class MapHandler:
    def __init__(self, cfg: MapConfig = CONFIG.map):
        """
        Function called on class instantiation, i.e. with a = MapHandler().
        Also handles the interaction with the camera, and image processing.
        """
        self._cfg = cfg

        self._map_tag_ids = cfg.map_tag_ids
        self._robot_tag_id = cfg.robot_tag_id
        self._map_corners_ids = None, None
        self._robot_corners_ids = None, None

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

    def _locate_aruco_tags(self, image: np.ndarray) -> list[Point] | None:
        """
        Within the image, locate the 4 corner aruco tags to get orientation,
        and spacing details of the map.
        """
        map_ids = {0, 1, 2, 3}
        tags = get_aruco_tag(image=image, tag_ids=list(map_ids))
        if tags is None:
            return None

        detected_tags, corners, ids = tags

        # Keep only tags with IDs 0-3
        map_tags = {tag.tid: tag for tag in detected_tags if tag.tid in map_ids}

        if len(map_tags) < 4:
            logger.error(f"Missing map tags. Expected {sorted(map_ids)}, got {sorted(map_tags.keys())}")
            return []

        # Filter corners and ids to match only tags 0-3
        if ids is not None:
            mask = np.isin(ids.flatten(), list(map_ids))
            filtered_corners = [c for c, keep in zip(corners, mask, strict=False) if keep]
            filtered_ids = ids[mask]
            self._map_corners_ids = (filtered_corners, filtered_ids)

        # Inner map corner of tag i (0:TL, 1:TR, 2:BR, 3:BL)
        return [
            map_tags[0].bottom_right_corner_pos,
            map_tags[1].bottom_left_corner_pos,
            map_tags[2].top_left_corner_pos,
            map_tags[3].top_right_corner_pos,
        ]

    def _preprocess_image(self, image: np.ndarray, aruco_tags_loc: list[Point]) -> np.ndarray:
        """
        Returns an image that is already warped, cropped to the map ROI, and blurred.
        """
        rows, cols = self._map.dimensions
        out_w, out_h = cols * self._cfg.px_per_cell, rows * self._cfg.px_per_cell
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
        cell_resolution: int,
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
    ) -> Point | None:
        """
        Locate the center of the largest color blob within the HSV range
        [lower, upper] and return its (x, y) pixel centroid in the warped image, or None if not found.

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
            return None

        # Pick the largest blob by area and compute its image moments
        # (weighted sum of particle values to find mass center)
        largest_blob = max(contours, key=cv2.contourArea)
        m = cv2.moments(largest_blob)
        if m["m00"] == 0:
            return None

        # Centroid in pixels: cx = m10 / m00, cy = m01 / m00
        return (m["m10"] / m["m00"], m["m01"] / m["m00"])

    def _px_to_cm(self, px: Point) -> Point:
        """
        Warped-image pixel (x, y) -> control frame (x, y) cm. The warped image has px_per_cell pixels per cell.
        """
        cm_per_px = self._map.cell_resolution / self._cfg.px_per_cell
        return (px[0] * cm_per_px, px[1] * cm_per_px)

    def _detect_obstacles(
        self,
        image: np.ndarray,
        dilation_margin: int,
    ) -> None:
        """
        Update the Grid cells with obstacle (trees, rocks) location and optional
        dilation margin (in number of grid cells).
        """
        if self._map.grid is None:
            return
        rows, cols = self._map.dimensions
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        raw_mask = cv2.inRange(hsv, self._cfg.tree_hsv.low, self._cfg.tree_hsv.high)

        # mask is on original image, resize to col, rows and interpolate between 0 - 255, check
        # >threshold to avoid computer noise detecting false obstacles
        raw_grid = (
            cv2.resize(raw_mask, (cols, rows), interpolation=cv2.INTER_AREA) > self._cfg.obstacle_detection_noise_threshold
        ).astype(np.uint8)

        # dilation, add a 1 near any cell that has a one
        self._dilation_margin = dilation_margin
        dilated_grid = raw_grid.astype(float) * self._cfg.obstacle_weight

        if dilation_margin > 0:
            # distanceTransform measures distance to the nearest 0-pixel,
            # so invert raw_grid so obstacles = 0 and free space = 1
            free_space = (raw_grid == 0).astype(np.uint8)
            dist = cv2.distanceTransform(free_space, cv2.DIST_L2, 5)

            # Mask of cells strictly inside the dilation margin (excluding original obstacles)
            in_margin = (dist > 0) & (dist <= dilation_margin)

            # Exponential decay: tune decay_rate to control how fast the cost drops off
            decay_rate = self._cfg.dilation_decay_rate
            self._dilation_mask = np.zeros_like(dilated_grid)
            self._dilation_mask[in_margin] = self._cfg.obstacle_weight * np.exp(-decay_rate * dist[in_margin])

            # Apply the exponential gradient to the grid
            dilated_grid[in_margin] = self._dilation_mask[in_margin]
        else:
            self._dilation_mask = np.zeros_like(dilated_grid)

        self._map.grid = dilated_grid

        if dilation_margin > 0:
            logger.debug(
                f"Obstacle dilation active: {dilation_margin} cell(s) "
                f"(+{int(np.sum(self._dilation_mask))} dilated grid cells)."
                f"Decay Factor = {self._cfg.dilation_decay_rate}"
            )

    def _detect_fire(self, image: np.ndarray) -> bool:
        """
        Detect fire position within Map, stored as goal in padded grid cells (row, col).
        Fire in HSV: red-orange Hue (0-15), high Saturation (160-255), Value (150-255).
        Returns False if the fire could not be found.
        """
        image_warped = self.warp(image)
        if image_warped is None:
            logger.error("Unable to warp Image.")
            return False

        px = self._find_blob_center(image_warped, self._cfg.fire_hsv.low, self._cfg.fire_hsv.high)
        if px is None:
            logger.error("Unable to detect Fire (goal).")
            return False

        cell = cm_to_cell_index(self._px_to_cm(px), self._map.cell_resolution, self._map.dimensions)
        self._map.goal_state = State(position=cell, heading=None)
        logger.info(f"Found Goal State= {self._map.goal_state}")
        return True

    def _detect_start(self, robot_tag_id: int, frame: np.ndarray) -> bool:
        """
        Detect robot start position within Map, stored in padded grid cells (row, col).
        Falls back to white blob detection, calls public get_robot_state() during generate().
        Returns False if the robot could not be found.
        """
        robot_state = self.get_robot_state(robot_tag_id=robot_tag_id, frame=frame)
        if robot_state is None:
            logger.error("Unable to detect Robot State.")
            return False

        cell = cm_to_cell_index(robot_state.position, self._map.cell_resolution, self._map.dimensions)
        self._map.start_state = State(position=cell, heading=robot_state.heading)
        logger.info(f"Found Start State= {self._map.start_state} (robot at {robot_state} cm)")
        return True

    def _post_process_grid(self) -> None:
        """
        Add a boundary around Grid and update dimensions to match this change.
        Must run before start / goal detection, which work in padded cell coordinates.
        """
        if self._map.grid is None:
            return

        # Pad on all 4 sides with obstacle cost
        pad = self._cfg.padding_cells
        self._map.grid = np.pad(self._map.grid, pad_width=pad, mode="constant", constant_values=self._cfg.obstacle_weight)
        self._map.dimensions = self._map.grid.shape

        if self._dilation_mask is not None:
            # update dilation to match padding added to map
            self._dilation_mask = np.pad(self._dilation_mask, pad_width=pad, mode="constant", constant_values=0)

    def display(self, robot_state: State | None = None, px_per_cell: int | None = None) -> np.ndarray | None:
        """
        Return a BGR image of the occupancy grid (obstacles black, dilation grey),
        with start (blue), goal (red) and, if given, the robot pose (orange, control frame in cm).
        Returns None if no map has been generated yet.
        """
        if self._map.grid is None:
            return None

        if px_per_cell is None:
            px_per_cell = self._cfg.display_px_per_cell

        vis_cfg = CONFIG.visualizer
        image = grid_to_image(self._map.grid, px_per_cell, self._cfg.obstacle_weight)
        sr, sc = self._map.start_state.position
        gr, gc = self._map.goal_state.position
        cv2.circle(image, to_px(sr + 0.5, sc + 0.5, px_per_cell), 6, vis_cfg.start_color, -1)  # cell centres
        cv2.circle(image, to_px(gr + 0.5, gc + 0.5, px_per_cell), 6, vis_cfg.goal_color, -1)
        if robot_state is not None:
            row, col = cm_to_cell(robot_state.position, self._map.cell_resolution)
            draw_pose(image, to_px(row, col, px_per_cell), robot_state.heading, vis_cfg.robot_color)
        return image

    def annotate_tags(self, frame: np.ndarray) -> np.ndarray:
        """Return a copy of the camera frame with all detected ArUco tags drawn on it."""
        image = frame.copy()
        cv2.aruco.drawDetectedMarkers(image, self._map_corners_ids[0], self._map_corners_ids[1])
        cv2.aruco.drawDetectedMarkers(image, self._robot_corners_ids[0], self._robot_corners_ids[1])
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

    def _warp_point(self, pt: Point) -> Point:
        """Project an (x, y) pixel coordinate from the undistorted frame into the warped frame."""
        p = self._transform_matrix @ np.array([pt[0], pt[1], 1.0])
        return (float(p[0] / p[2]), float(p[1] / p[2]))

    def get_robot_state(
        self,
        frame: np.ndarray,
        robot_tag_id: int | None = None,
    ) -> State | None:
        """
        Locate the robot's ArUco tag in a new (undistorted) camera frame and return its State
        in the control frame: (x, y) cm from the map's inner top-left corner, heading in degrees (0 = north, clockwise).
        If the tag is not visible, falls back to white blob detection (heading=None).
        Returns None if the robot can't be found at all (e.g. camera covered).
        Pass `warped` (= self.warp(frame)) if already computed, to avoid warping twice.
        """
        if robot_tag_id is None:
            robot_tag_id = self._robot_tag_id

        tags = get_aruco_tag(image=frame, tag_ids=[robot_tag_id])
        if tags is None:
            return None

        robot_tags, corners, ids = tags
        self._robot_corners_ids = corners, ids

        if not robot_tags:
            logger.debug("No Robot Tag found.")
            return None

        if self._transform_matrix is None:
            logger.warning("Transform matrix not initialised; call generate() first.")
            return None

        tag = robot_tags[0]

        # Project tag position and orientation corners from undistorted frame to warped frame coords
        new_pos = self._warp_point(tag.state.position)
        tl = self._warp_point(tag.top_left_corner_pos)
        bl = self._warp_point(tag.bottom_left_corner_pos)
        heading_deg = float(np.degrees(np.arctan2(tl[0] - bl[0], -(tl[1] - bl[1]))))

        return State(position=self._px_to_cm(new_pos), heading=heading_deg)

    def generate(
        self,
        frame: np.ndarray,
        cell_resolution: int | None = None,
        map_width: float | None = None,
        map_height: float | None = None,
        dilation_margin: int | None = None,
    ) -> Map | None:
        """
        Function to display map after generation.

        Args:
        - frame (np.ndarray): The image of the map from which we want to generate the map.
        - cell_resolution (int): Desired cell width/height (in cm)
        - map_width (float): Physical map width (in cm)
        - map_height (float): Physical map height (in cm)
        - dilation_margin (int): Obstacle dilation margin (in number of grid cells)
        """
        if cell_resolution is None:
            cell_resolution = self._cfg.cell_resolution
        if map_width is None:
            map_width = self._cfg.width
        if map_height is None:
            map_height = self._cfg.height
        if dilation_margin is None:
            dilation_margin = self._cfg.dilation_margin

        if frame is None:
            logger.error("None object passed for 'image_path'. Please ensure a valid object of type 'str' or 'Path' is passed.")
            return

        aruco_tags_loc = self._locate_aruco_tags(image=frame)

        if aruco_tags_loc is None:
            logger.error("Failed to generate ArUco tag List.")
            return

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

        # pad first: start / goal are stored in padded cell coordinates
        self._post_process_grid()
        if not self._detect_fire(frame) or not self._detect_start(self._robot_tag_id, frame):
            return None

        return self._map
