from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

CONFIG_PATH = Path(__file__).with_name("config.yaml")


@dataclass(frozen=True)
class RuntimeConfig:
    debug: bool
    is_linux: bool
    camera_index: int
    loop_sleep: float
    max_dt: float
    tdm_default_sleep: float
    node_timeout: float


@dataclass(frozen=True)
class HSVRange:
    low: np.ndarray
    high: np.ndarray

    @classmethod
    def from_dict(cls, d: dict) -> "HSVRange":
        return cls(
            low=np.array(d["low"]),
            high=np.array(d["high"]),
        )


@dataclass(frozen=True)
class MapConfig:
    map_tag_ids: list[int]
    robot_tag_id: int
    cell_resolution: int
    width: float
    height: float
    dilation_margin: int
    padding_cells: int
    px_per_cell: int
    display_px_per_cell: int
    obstacle_detection_noise_threshold: int
    dilation_decay_rate: float
    obstacle_weight: float
    tree_hsv: HSVRange
    fire_hsv: HSVRange
    robot_hsv: HSVRange

    @classmethod
    def from_dict(cls, d: dict) -> "MapConfig":
        hsv = d["hsv"]
        return cls(
            map_tag_ids=list(d["map_tag_ids"]),
            robot_tag_id=d["robot_tag_id"],
            cell_resolution=d["cell_resolution"],
            width=d["width"],
            height=d["height"],
            dilation_margin=d["dilation_margin"],
            padding_cells=d["padding_cells"],
            px_per_cell=d["px_per_cell"],
            display_px_per_cell=d["display_px_per_cell"],
            obstacle_detection_noise_threshold=d["obstacle_detection_noise_threshold"],
            dilation_decay_rate=d["dilation_decay_rate"],
            obstacle_weight=d["obstacle_weight"],
            tree_hsv=HSVRange.from_dict(hsv["tree"]),
            fire_hsv=HSVRange.from_dict(hsv["fire"]),
            robot_hsv=HSVRange.from_dict(hsv["robot"]),
        )


@dataclass(frozen=True)
class PathPlanningConfig:
    prune: bool
    max_prune_dist: int
    max_prune_cost: float
    turning_weight: float
    movement_weight: float
    obstacle_weight: float
    display_px_per_cell: int


@dataclass(frozen=True)
class PIDControlConfig:
    Kp: float
    Ki: float
    Kd: float

    @classmethod
    def from_dict(cls, d: dict) -> "PIDControlConfig":
        return cls(
            Kp=float(d["Kp"]),
            Ki=float(d["Ki"]),
            Kd=float(d["Kd"]),
        )


@dataclass(frozen=True)
class PathFollowingConfig:
    lookahead_dist: float
    goal_tolerance: float
    heading_threshold: float
    turn_threshold: float
    translational_speed: int
    max_rotation: int
    rotational_speed: int
    max_speed: int
    smoothstep_multiplier: int
    pid_control: PIDControlConfig

    @classmethod
    def from_dict(cls, d: dict) -> "PathFollowingConfig":
        return cls(
            lookahead_dist=d["lookahead_dist"],
            goal_tolerance=d["goal_tolerance"],
            heading_threshold=d["heading_threshold"],
            turn_threshold=d["turn_threshold"],
            translational_speed=d["translational_speed"],
            max_rotation=d["max_rotation"],
            rotational_speed=d["rotational_speed"],
            max_speed=d["max_speed"],
            smoothstep_multiplier=d["smoothstep_multiplier"],
            pid_control=PIDControlConfig.from_dict(d["pid_control"]),
        )


@dataclass(frozen=True)
class LocalAvoidanceConfig:
    num_forward_sensors: int
    go_forward_duration: float
    thresholds_activation: list[int]
    thresholds_trigger: list[int]
    thresholds_reverse: list[int]
    forward_speed: int
    reverse_speed: int
    turn_speed: int
    w_l: list[int]
    w_r: list[int]
    sensor_scale: int


@dataclass(frozen=True)
class CalibrationConfig:
    v_coef: float
    w_coef: float
    img_count: int
    camera_index: int
    window_width: int
    window_height: int
    squares_x: int
    squares_y: int
    square_length: float
    marker_length: float


@dataclass(frozen=True)
class ParticleFilterConfig:
    n_particles: int
    init_pos_std_cm: float
    init_heading_std_deg: float
    v_scale_std: float
    w_scale_std: float
    drift_deg_per_sqrt_cm: float
    resample_pos_std_cm: float
    resample_heading_std_deg: float
    camera_pos_std_cm: float
    camera_heading_std_deg: float
    ppcm: int
    gridline_cm: int


@dataclass(frozen=True)
class KidnappingConfig:
    ground_threshold: int
    min_lifted_steps: int


@dataclass(frozen=True)
class StateMachineConfig:
    led_stop: tuple[int, int, int]
    led_kidnapped: tuple[int, int, int]
    led_restart: tuple[int, int, int]
    led_goal_reached: tuple[int, int, int]
    led_error: tuple[int, int, int]

    @classmethod
    def from_dict(cls, d: dict) -> "StateMachineConfig":
        return cls(
            led_stop=tuple(d["led_stop"]),
            led_kidnapped=tuple(d["led_kidnapped"]),
            led_restart=tuple(d["led_restart"]),
            led_goal_reached=tuple(d["led_goal_reached"]),
            led_error=tuple(d["led_error"]),
        )


@dataclass(frozen=True)
class VisualizerConfig:
    window_name: str
    window_w: int
    window_h: int
    bg_color: tuple[int, int, int]
    text_color: tuple[int, int, int]
    path_color: tuple[int, int, int]
    explored_color: tuple[int, int, int]
    start_color: tuple[int, int, int]
    goal_color: tuple[int, int, int]
    robot_color: tuple[int, int, int]
    particle_color: tuple[int, int, int]
    estimate_color: tuple[int, int, int]
    gridline_color: tuple[int, int, int]
    tag_color: tuple[int, int, int]

    @classmethod
    def from_dict(cls, d: dict) -> "VisualizerConfig":
        return cls(
            window_name=d["window_name"],
            window_w=d["window_w"],
            window_h=d["window_h"],
            bg_color=tuple(d["bg_color"]),
            text_color=tuple(d["text_color"]),
            path_color=tuple(d["path_color"]),
            explored_color=tuple(d["explored_color"]),
            start_color=tuple(d["start_color"]),
            goal_color=tuple(d["goal_color"]),
            robot_color=tuple(d["robot_color"]),
            particle_color=tuple(d["particle_color"]),
            estimate_color=tuple(d["estimate_color"]),
            gridline_color=tuple(d["gridline_color"]),
            tag_color=tuple(d["tag_color"]),
        )


@dataclass(frozen=True)
class CameraCalibrationConfig:
    size: tuple[int, int]
    camera_matrix: np.ndarray
    dist_coeff: np.ndarray

    @classmethod
    def from_dict(cls, d: dict) -> "CameraCalibrationConfig":
        w, h = map(int, d["size"])
        return cls(
            size=(w, h),
            camera_matrix=np.array(d["camera_matrix"], dtype=np.float64).reshape(3, 3),
            dist_coeff=np.array(d["dist_coeff"], dtype=np.float64).ravel(),
        )


@dataclass(frozen=True)
class AppConfig:
    runtime: RuntimeConfig
    map: MapConfig
    path_planning: PathPlanningConfig
    path_following: PathFollowingConfig
    local_avoidance: LocalAvoidanceConfig
    calibration: CalibrationConfig
    particle_filter: ParticleFilterConfig
    kidnapping: KidnappingConfig
    state_machine: StateMachineConfig
    visualizer: VisualizerConfig
    camera_calibration: CameraCalibrationConfig

    @classmethod
    def load(cls, path: Path = CONFIG_PATH) -> "AppConfig":
        with open(path) as f:
            raw = yaml.safe_load(f)

        map_cfg = MapConfig.from_dict(raw["map"])
        return cls(
            runtime=RuntimeConfig(**raw["runtime"]),
            map=map_cfg,
            path_planning=PathPlanningConfig(
                **raw["path_planning"],
                obstacle_weight=map_cfg.obstacle_weight,
                display_px_per_cell=map_cfg.display_px_per_cell,
            ),
            path_following=PathFollowingConfig.from_dict(raw["path_following"]),
            local_avoidance=LocalAvoidanceConfig(**raw["local_avoidance"]),
            calibration=CalibrationConfig(**raw["calibration"]),
            particle_filter=ParticleFilterConfig(**raw["particle_filter"]),
            kidnapping=KidnappingConfig(**raw["kidnapping"]),
            state_machine=StateMachineConfig.from_dict(raw["state_machine"]),
            visualizer=VisualizerConfig.from_dict(raw["visualizer"]),
            camera_calibration=CameraCalibrationConfig.from_dict(raw["camera_calibration"]),
        )


CONFIG = AppConfig.load()
