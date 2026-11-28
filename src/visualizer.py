import cv2
import numpy as np

WINDOW_NAME = "Thymio"
WINDOW_W, WINDOW_H = 1280, 720

# Colors (BGR)
BG = (40, 40, 40)
TEXT = (255, 255, 255)
PATH_COLOR = (0, 200, 0)
EXPLORED_COLOR = (200, 240, 200)
START_COLOR = (255, 0, 0)
GOAL_COLOR = (0, 0, 255)
ROBOT_COLOR = (0, 165, 255)
PARTICLE_COLOR = (255, 0, 255)
ESTIMATE_COLOR = (0, 0, 255)
GRIDLINE_COLOR = (220, 220, 220)
TAG_COLOR = (0, 255, 0)


def to_px(row: float, col: float, scale: float) -> tuple[int, int]:
    """Convert (row, col) coordinates to (x, y) pixel coordinates, with `scale` pixels per unit."""
    return int(col * scale), int(row * scale)


def grid_to_image(grid: np.ndarray, px_per_cell: int, max_value: float) -> np.ndarray:
    """
    Turn an occupancy grid into a BGR image: 0 (free) -> white, max_value (obstacle) -> black,
    values in between (dilation) -> grey. Each cell becomes px_per_cell x px_per_cell pixels.
    """
    rows, cols = grid.shape
    gray = (255 * (1.0 - np.clip(grid / max_value, 0.0, 1.0))).astype(np.uint8)
    big = cv2.resize(gray, (cols * px_per_cell, rows * px_per_cell), interpolation=cv2.INTER_NEAREST)
    return cv2.cvtColor(big, cv2.COLOR_GRAY2BGR)


def draw_pose(image: np.ndarray, center: tuple[int, int], heading: float | None, color: tuple[int, int, int]) -> None:
    """Draw a pose: a circle, plus an arrow if the heading is known (degrees, 0 = north, clockwise positive)."""
    cv2.circle(image, center, 7, color, 2)
    if heading is not None:
        h = np.radians(heading)
        tip = (int(center[0] + 18 * np.sin(h)), int(center[1] - 18 * np.cos(h)))
        cv2.arrowedLine(image, center, tip, color, 2, tipLength=0.4)


def _fit(image: np.ndarray | None, w: int, h: int, title: str) -> np.ndarray:
    """
    Resize an image to fit inside a (w, h) panel, keeping its aspect ratio, and add a title.
    If the image is None, show an empty panel instead.
    """
    panel = np.full((h, w, 3), BG, dtype=np.uint8)
    if image is not None:
        scale = min(w / image.shape[1], h / image.shape[0])
        new_w, new_h = int(image.shape[1] * scale), int(image.shape[0] * scale)
        x0, y0 = (w - new_w) // 2, (h - new_h) // 2
        panel[y0 : y0 + new_h, x0 : x0 + new_w] = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    else:
        cv2.putText(panel, "waiting... (press 'm')", (10, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, TEXT, 1)

    (text_w, text_h), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(panel, (0, 0), (text_w + 20, text_h + 16), BG, -1)
    cv2.putText(panel, title, (10, text_h + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, TEXT, 2)
    return panel


def render(
    camera_frame: np.ndarray | None,
    warped_frame: np.ndarray | None = None,
    map_image: np.ndarray | None = None,
    particles_image: np.ndarray | None = None,
    status: str = "",
) -> np.ndarray:
    """
    Arrange the images into one window: camera on the left half, the three diagrams stacked on the right half.
    Any image can be None, its panel is then left empty.
    """
    half_w, third_h = WINDOW_W // 2, WINDOW_H // 3

    left = _fit(camera_frame, half_w, WINDOW_H, "Camera")
    right = np.vstack(
        [
            _fit(warped_frame, half_w, third_h, "Warped"),
            _fit(map_image, half_w, third_h, "Map + path"),
            _fit(particles_image, half_w, WINDOW_H - 2 * third_h, "Particle filter"),
        ]
    )

    image = np.hstack([left, right])
    if status:
        cv2.putText(image, status, (10, WINDOW_H - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, TEXT, 2)
    return image


def show(image: np.ndarray) -> None:
    """Display the combined image (call cv2.waitKey once per loop afterwards)."""
    cv2.imshow(WINDOW_NAME, image)
