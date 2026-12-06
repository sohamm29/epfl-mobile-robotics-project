import re
from pathlib import Path

import cv2
import numpy as np
import yaml
from loguru import logger

from src.config import CONFIG, CONFIG_PATH, CalibrationConfig


class MapCameraCalibrator:
    def __init__(self, cfg: CalibrationConfig = CONFIG.calibration) -> None:
        self._cfg = cfg
        self._img_count = cfg.img_count

        self._ARUCO_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_50)
        self._SQUARES_X = cfg.squares_x
        self._SQUARES_Y = cfg.squares_y
        self._SQUARE_LENGTH = cfg.square_length  # Square side length (in cm)
        self._MARKER_LENGTH = cfg.marker_length  # ArUco marker side length (in cm)
        self._board = cv2.aruco.CharucoBoard(
            (self._SQUARES_X, self._SQUARES_Y), self._SQUARE_LENGTH, self._MARKER_LENGTH, self._ARUCO_DICT
        )

        detector_params = cv2.aruco.DetectorParameters()
        detector_params.markerBorderBits = 1
        self._detector = cv2.aruco.CharucoDetector(self._board, cv2.aruco.CharucoParameters(), detector_params)

    def _calc_calibration(self, images: list) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
        """
        Using a list of captured images containing the Charuco board, compute the calibration of the camera to remove
        any distortion effects
        """
        all_obj_points = []
        all_img_points = []
        image_size = None
        error: float = 0.0
        camera_matrix: np.ndarray | None = None
        dist_coeffs: np.ndarray | None = None

        for img in images:
            grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            size = grey.shape[::-1]  # (w, h)
            if image_size is not None and size != image_size:
                raise RuntimeError(f"Calibration images have different sizes: {image_size} vs {size}")
            image_size = size
            charuco_corners, charuco_ids, _, _ = self._detector.detectBoard(grey)

            if charuco_ids is not None and len(charuco_ids) >= 6:
                obj_points, img_points = self._board.matchImagePoints(charuco_corners, charuco_ids)
                all_obj_points.append(obj_points)
                all_img_points.append(img_points)

        if len(all_obj_points) < 3:
            raise RuntimeError("Take more photographs of the board.")

        error, camera_matrix, dist_coeffs, _, _ = cv2.calibrateCamera(all_obj_points, all_img_points, image_size, None, None)
        print(f"reprojection error: {error:.4f} pixels, image size: {image_size[0]}x{image_size[1]}")
        return camera_matrix, dist_coeffs, image_size

    def calibrate_camera(self, load_images: bool = False) -> None:
        """
        First take a specific number of images using the camera, then run the camera calibration procedure.
        """
        images = []

        if load_images:
            IMG_PATH = Path(__file__).parent.resolve() / "temp"
            i = 0
            while i < self._img_count:
                try:
                    new_img = cv2.imread(IMG_PATH / f"img_{i}.png")
                    images.append(new_img)
                    i += 1
                except Exception as e:
                    if i == 0:
                        logger.error("No image files could be loaded.")
                        raise e
            logger.debug(f"Loaded all images. Last file: img_{i-1}.png")
        else:
            i = 0
            cam = cv2.VideoCapture(self._cfg.camera_index)
            cv2.namedWindow("test", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("test", self._cfg.window_width, self._cfg.window_height)
            p = Path(__file__).parent.resolve() / "temp"
            p.mkdir(parents=True, exist_ok=True)

            print("Begin charuco calibration")
            while i < self._img_count:
                ret, frame = cam.read()

                if not ret:
                    print("failed to grab frame")
                    break
                cv2.imshow("test", frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("p"):
                    images.append(frame)
                    image_path = p / f"img_{i}.png"
                    cv2.imwrite(image_path, frame)
                    i += 1
                    print(f"Picture taken: {i}/{self._img_count}")
                elif key == ord("q"):
                    print("Exiting...")
                    break

            if i < self._img_count:
                raise Exception("Calibration not successful")

        camera_matrix, dist_coeff, image_size = self._calc_calibration(images)
        self._save_calibration(camera_matrix, dist_coeff, image_size)

        print("Calibration was successful.")
        return None

    def _save_calibration(self, camera_matrix: np.ndarray, dist_coeff: np.ndarray, image_size: tuple[int, int]) -> None:
        """
        Write the calibration (with the image size it was computed at) into config.yaml, replacing any previous
        camera_calibration block so the matrix and its size can never come from different calibrations.
        """
        block = yaml.dump(
            {
                "camera_calibration": {
                    "size": [int(image_size[0]), int(image_size[1])],
                    "camera_matrix": camera_matrix.tolist(),
                    "dist_coeff": dist_coeff.tolist(),
                }
            },
            default_flow_style=False,
            sort_keys=False,
        )
        text = CONFIG_PATH.read_text()
        # drop the old top-level camera_calibration block (up to the next top-level key/comment or end of file)
        text = re.sub(r"^camera_calibration:.*?(?=^\S|\Z)", "", text, flags=re.MULTILINE | re.DOTALL)
        text = text.rstrip("\n")
        sep = "\n" if text.splitlines()[-1].startswith("#") else "\n\n"  # keep a heading comment attached
        CONFIG_PATH.write_text(text + sep + block)

    def load_calibration(self) -> list:
        calib = CONFIG.camera_calibration
        w, h = calib.size
        return [
            calib.camera_matrix,
            calib.dist_coeff,
            w,
            h,
        ]


if __name__ == "__main__":
    map_camera = MapCameraCalibrator()
    map_camera.calibrate_camera(load_images=False)
