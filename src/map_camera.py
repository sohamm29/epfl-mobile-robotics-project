import cv2
from pathlib import Path
import numpy as np
import yaml
from loguru import logger

CONFIG_PATH = Path(__file__).with_name("config.yaml")

class MapCamera:
    def __init__(self, img_count: int = 15) -> None:
        self._img_count = img_count

        self._ARUCO_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_50)
        self._SQUARES_X = 5               
        self._SQUARES_Y = 7
        self._SQUARE_LENGTH = 2.5                   # Square side length (in cm)
        self._MARKER_LENGTH = 1.8                   # ArUco marker side length (in cm)
        self._board = cv2.aruco.CharucoBoard(
            (self._SQUARES_X, self._SQUARES_Y),
            self._SQUARE_LENGTH,
            self._MARKER_LENGTH,
            self._ARUCO_DICT
        )

        detector_params = cv2.aruco.DetectorParameters()
        detector_params.markerBorderBits = 1
        self._detector = cv2.aruco.CharucoDetector(
            self._board, cv2.aruco.CharucoParameters(), detector_params)

    def _calc_calibration(self, images: list) -> tuple[np.ndarray, np.ndarray]:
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
            image_size = grey.shape[::-1]
            charuco_corners, charuco_ids, _, _ = self._detector.detectBoard(grey)

            if charuco_ids is not None and len(charuco_ids) >= 6:
                obj_points, img_points = self._board.matchImagePoints(
                    charuco_corners, charuco_ids)
                all_obj_points.append(obj_points)
                all_img_points.append(img_points)

        if len(all_obj_points) < 3:
            raise RuntimeError('Take more photographs of the board.')

        error, camera_matrix, dist_coeffs, _, _ = cv2.calibrateCamera(
            all_obj_points, all_img_points, image_size, None, None)
        print(f'reprojection error: {error:.4f} pixels')
        return camera_matrix, dist_coeffs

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
                except:
                    if i == 0:
                        raise Exception("No image files could be loaded.")
                    logger.debug(f"Loaded all images. Last file: img_{i-1}.png")
                i += 1
        else:
            i = 0
            cam = cv2.VideoCapture(1)
            cv2.namedWindow("test")
            p = Path("temp/")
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

        camera_matrix, dist_coeff = self._calc_calibration(images)
        with open(CONFIG_PATH, "a") as outfile:
            yaml.dump(
                {"camera_calibration": {
                    "camera_matrix": camera_matrix.tolist(),
                    "dist_coeff": dist_coeff.tolist()
                }},
                outfile,
                default_flow_style=False
            )

        print("Calibration was successful.")
        return None

    def load_calibration(self) -> list:
        with open(CONFIG_PATH) as f:
            calib_params = yaml.safe_load(f)["camera_calibration"]
            w, h = map(int, calib_params["size"])
        return np.array(calib_params["camera_matrix"], dtype=np.float64).reshape(3, 3), np.array(calib_params["dist_coeff"], dtype=np.float64).ravel(), w, h

if __name__=="__main__":
    map_camera = MapCamera()
    map_camera.calibrate_camera(load_images=True)