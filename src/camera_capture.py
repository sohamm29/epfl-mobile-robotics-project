import cv2
import numpy as np
import time

from pathlib import Path
import yaml

cam = cv2.VideoCapture(1)
aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_50)
aruco_detector = cv2.aruco.ArucoDetector(aruco_dict, cv2.aruco.DetectorParameters())

CONFIG_PATH = Path(__file__).with_name("config.yaml")


with open(CONFIG_PATH) as f:
    config: dict = yaml.safe_load(f)
PPCM = config["map"]["ppcm"]                    # Pixels per cm - desired resolution of the map
MAP_WIDTH, MAP_HEIGHT = config["map"]["size"]   # size of the warped region (cm)

map_corners = None
warp_corners = None
state = [[0, 0], 0]

while True:
    ret, frame = cam.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    corners, ids, rejected = aruco_detector.detectMarkers(gray)

    if ids is not None:
        cv2.aruco.drawDetectedMarkers(frame, corners, ids)

        markers_raw = {int(i): c.reshape(4,2) for c, i in zip(corners, ids.flatten())}

        if map_corners is None or cv2.waitKey(1) & 0xFF == ord("m"):
            if all(k in markers_raw for k in (0, 1, 2, 3)):
                # Select the corners of the map, formed by the inner corner of each aruco tag
                map_corners = np.array([
                    markers_raw[0][2], # TL anchor bottom right
                    markers_raw[1][3], # TR
                    markers_raw[2][0], # BR
                    markers_raw[3][1], # BL
                ], dtype=np.float32)
                warp_corners = np.array([
                    [0, 0],                                     # TL
                    [MAP_WIDTH*PPCM - 1, 0],                    # TR
                    [MAP_WIDTH*PPCM - 1, MAP_HEIGHT*PPCM - 1],  # BR
                    [0, MAP_HEIGHT*PPCM - 1]                    # BL
                ], dtype=np.float32)
                warp_matrix = cv2.getPerspectiveTransform(map_corners, warp_corners)
            else:
                print("ERROR: Cannot find aruco corners")

        if map_corners is not None:
            warp_frame = cv2.warpPerspective(frame, warp_matrix, (MAP_WIDTH*PPCM, MAP_HEIGHT*PPCM))
            warp_gray = cv2.cvtColor(warp_frame, cv2.COLOR_BGR2GRAY)

            robot_marker = [c.reshape(4,2) for c, i in zip(corners, ids.flatten()) if int(i)==4]

            if len(robot_marker) > 1:
                raise Exception("Too many Aruco tags with id 4 detected.")
            elif robot_marker:
                pts = cv2.perspectiveTransform(
                    robot_marker[0].reshape(-1, 1, 2).astype(np.float32), warp_matrix
                ).reshape(4, 2)

                # Find the coordinates of the robot centroid
                x, y = pts.mean(axis=0)
                cv2.circle(warp_frame, (int(x), int(y)), 8, (0, 255, 0), -1)

                dx, dy = pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]
                cv2.line(warp_frame, (int(x), int(y)), (int(x+dx), int(y+dy)), (0, 0, 255), 2)
                heading = np.atan2(dy, dx) * 180 / np.pi

                state = [np.array([x, y]), heading]
                print(f"{time.time():.2f} ¦ State: {state}")
            else:
                print("No robot detected")
            
    cv2.imshow("aruco", frame)
    if map_corners is not None:
        cv2.imshow("warped", warp_frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cam.release()
cv2.destroyAllWindows()
