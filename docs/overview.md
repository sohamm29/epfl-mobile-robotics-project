# Codebase & Architecture Overview

This document provides a high-level overview of the **Sauvabelin** codebase, illustrating how the individual Python modules in `src/` connect and how data flows from offline calibration to the real-time 10 Hz control loop.

---

## 1. Prerequisite & Supporting Files (Run / Loaded in Advance)

Before the main robot loop can run, camera lens distortion must be calibrated offline, and shared configuration and data structures are loaded across all modules:

| File | Role in the System |
| :--- | :--- |
| **`map_camera_calibrator.py`** | **Standalone prerequisite (run in advance).** Captures images of a ChArUco board (`calibrate_camera()`) to compute the intrinsic camera matrix and lens distortion coefficients, writing them directly to `config.yaml`. During runtime, `map_handler.py` loads these parameters via `load_calibration()` so camera distortion is removed before perspective warping. |
| **`config.yaml` & `config.py`** | **Centralized configuration.** `config.yaml` stores all tunable parameters and the saved `camera_calibration` matrix. `config.py` parses the YAML file at import time into a frozen `CONFIG` object consumed by every module. |
| **`data_types.py`** | **Shared data contracts.** Defines the dataclasses and enums passed between files: `Map`, `Path`, `State`, `ArucoTag`, `SensorData`, `Command`, and `Mode`. |
| **`utils.py`** | **Hardware I/O & coordinate helpers.** Bridges `main.py` and the Thymio hardware (`read_sensor_data()`, `apply_command()`), provides ArUco marker detection (`get_aruco_tag()`), and converts between grid cells and centimeter control frames (`cm_to_cell_index()`, `cell_to_cm()`). |

---

## 2. System Execution & File Flow Diagram

The diagram below traces the end-to-end execution flow across files, numbered **`[0]`** through **`[11]`** for storytelling.

```mermaid
flowchart TD
    subgraph OfflinePrep["Offline Prerequisite - Run in Advance"]
        S0["0. Computer Camera Calibration"]
        CFG["config.yaml and config.py"]
        S0 -->|save_calibration| CFG
    end

    subgraph Init["main.py - Initialization"]
        S1["1. main.py - setup_robot"]
        S2["2. map_handler.py - MapHandler init"]
        S1 -->|Instantiate modules| S2
    end

    CFG -->|load_calibration| S2

    subgraph MainLoop["main.py - 10 Hz Camera and Control Loop"]
        S3["3. Frame Acquisition"]
        S4["4. Frame Processing"]
        S5["5. Live GUI Display"]

        S3 -->|Raw frame| S4
        S4 -->|Undistorted warped frames and camera State| S5

        subgraph OfflineLoop["On m Key Pressed"]
            S6["6. map_handler.py - generate"]
            S7["7. path_planning.py - plan"]
            S6 -->|Map| S7
        end

        S5 -->|Key m pressed| S6

        subgraph OnlineLoop["Online Loop"]
            S8["8. First valid online frame"]
            S9["9. read_sensor_data"]
            S10["10. state_machine.py - step"]
            S11["11. apply_command"]

            S8 -->|Initialized| S9
            S9 -->|SensorData| S10
            S10 -->|Command| S11
        end

        S7 -->|Map and Path ready| S8
        S5 -->|Next 100 ms tick| S9
        S11 -->|Next 10 Hz cycle| S3
    end

    S2 -->|Enter while True loop| S3
```

### Step-by-Step Storytelling of the System Flow

- **`[0]` Advance Camera Calibration (`map_camera_calibrator.py` $\rightarrow$ `config.yaml`)**: Run separately in advance. It captures multiple views of a ChArUco calibration board, calculates the intrinsic camera matrix and lens distortion coefficients, and writes them to `config.yaml` (loaded by `config.py`).

- **`[1]` Robot & Custom Event Setup (`main.py`)**: Launching `main.py` calls `setup_robot()`, which connects to the Thymio via `tdmclient`, decreases the client sleep interval so the loop easily keeps up with the 10 Hz camera feed, registers and compiles the custom Aseba `actuate` event (for setting left/right motor targets and top RGB LEDs in one event), and waits for the onboard sensor variables (`prox.horizontal`, `prox.ground.delta`, `motor.left.speed`, `motor.right.speed`) to populate.

- **`[2]` Module Instantiation & Calibration Loading (`main.py` $\rightarrow$ `map_handler.py`)**: `main.py` instantiates `MapHandler`, `PathPlanner`, `PathFollower`, and `LocalAvoider`. Inside `MapHandler.__init__()`, `MapCameraCalibrator().load_calibration()` retrieves the saved calibration from `config.py` and precomputes the OpenCV undistortion maps.

- **`[3]` 10 Hz Camera Frame Acquisition (`main.py`)**: The main loop runs at the camera refresh rate of **10 Hz (once every 100 ms)**, reading a new raw frame via `cam.read()`.

- **`[4]` Undistortion, Warping & Camera Pose Extraction (`map_handler.py`)**: Every frame is passed and undistorted (using the pre-calibrated parameters from `[0]`). If a map is active, `map_handler.get_robot_state()` locates the robot's ArUco tag (or white blob fallback) via `utils.get_aruco_tag()`.

- **`[5]` Live Visualization (`visualizer.py` $\leftarrow$ `map_handler.py`, `path_planning.py`, `pose_estimation.py`)**: `main.py` calls `visualise()`, which collects annotated images from map_handler, path_planner and pose_estimator.

- **`[6]` Map Generation on `'m'` Keystroke (`main.py` $\rightarrow$ `map_handler.py`)**: Pressing `'m'` triggers `offline_loop()`. The map handler then locates the 4 corner ArUco markers, initializes the perspective warp matrix, builds the padded & dilated occupancy grid, and detects the robot start cell and fire goal cell to produce a `Map` object.

- **`[7]` Global Path Planning (`main.py` $\rightarrow$ `path_planning.py`)**: Immediately after map generation, `offline_loop()` passes the `Map` to `path_planner.plan()`, which computes and returns the global `Path` waypoints from start to fire.

- **`[8]` Online Pipeline Lazy Initialization (`main.py` $\rightarrow$ `pose_estimation.py`, `path_following.py`, `state_machine.py`)**: On the first frame after `Map` and `Path` exist and the robot's ArUco tag is visible (providing position and heading), `main.py` initializes `PoseEstimator(init_state=camera_state)`, calls `path_follower.setup(path)`, and constructs the `StateMachine` with references to all module instances.

- **`[9]` Sensor Data Packaging (`main.py` $\rightarrow$ `utils.py` $\rightarrow$ `data_types.py`)**: On each 100 ms tick, `main.py` computes the elapsed step time `dt` and calls `utils.read_sensor_data()`, packaging the Thymio's live onboard variables and the overhead camera `State` into a `SensorData` object.

- **`[10]` State Machine Step (`main.py` $\rightarrow$ `state_machine.py`)**: `main.py` calls `state_machine.step(sensor_data)`, which coordinates the estimation, navigation, and avoidance modules (detailed in Section 3 below) and returns a `Command` (left/right motor speeds and LED color) along with any updated `Path`.

- **`[11]` Command Actuation (`main.py` $\rightarrow$ `utils.py` $\rightarrow$ Thymio)**: `utils.apply_command(node, cmd)` fires the custom `actuate` event to the Thymio robot, and `await client.sleep(LOOP_SLEEP)` yields briefly so `tdmclient` refreshes incoming sensor readings before the next 100 ms frame arrives.

---

## 3. State Machine Flow Diagram (`state_machine.py`)

Once `main.py` calls `state_machine.step(sensor_data)` every 100 ms, `state_machine.py` acts as the central orchestrator. It does not perform low-level filtering, planning, or motor control itself; instead, it transitions between operating modes (`Mode` enum in `data_types.py`) and delegates work to the specialized module files.

```mermaid
flowchart TD
    Start(["main.py calls state_machine.step at 10 Hz"])

    subgraph TickStart["Per-Step Guard and Pose Update - Every 100 ms"]
        SM1["1. Update Pose - iff PF or LA"]
        SM2["2. Kidnapping Check"]
        SM3["3. Obstacle Check"]

        SM1 -->|Updated State| SM2
        SM2 -->|Not kidnapped| SM3
    end

    Start --> SM1

    PF["4. Mode.PATH_FOLLOWING"]
    LA["5. Mode.LOCAL_AVOIDANCE"]
    KID["6. Mode.KIDNAPPED"]
    RST["7. Mode.RESTART"]
    GOAL(["8. Mode.GOAL_REACHED"])
    ERR(["9. Mode.ERROR"])

    SM3 -->|should_activate is False| PF
    SM3 -->|should_activate is True| LA

    PF -->|should_activate is True| LA
    LA -->|should_activate is False| PF

    SM2 -->|is_kidnapped is True| KID
    PF -->|is_kidnapped is True| KID
    LA -->|is_kidnapped is True| KID

    KID -->|is_kidnapped is False| RST
    RST -->|No camera pose with heading yet| KID
    RST -->|New Path generated and loaded| PF
    RST -->|path_planner plan fails| ERR

    PF -->|goal_reached is True| GOAL
```

### Step-by-Step Storytelling of `state_machine.py`

- **`[1]` Pose Estimation Update (`state_machine.py` $\rightarrow$ `pose_estimation.py`)**: At the beginning of every `step()`, if the robot is actively driving (`Mode.PATH_FOLLOWING` or `Mode.LOCAL_AVOIDANCE`), `state_machine.py` feeds the measured wheel speeds and `dt` into `pose_estimator.move()` (odometry prediction) and the camera measurement into `pose_estimator.sense()` (Bayes update), then queries `pose_estimator.get_estimate()` to update `self._current_state`.

- **`[2]` Kidnapping Detection (`state_machine.py` $\rightarrow$ `pose_estimation.py`)**: Next, `pose_estimator.is_kidnapped()` checks `sensor_data.prox_ground` to see if the robot has been lifted off the ground for consecutive steps:
  - If lifted (`True`), the mode immediately switches to **`[6]` `Mode.KIDNAPPED`**.
  - If the robot was already in `Mode.KIDNAPPED` and is placed back down (`False`), the mode transitions to **`[7]` `Mode.RESTART`**.

- **`[3]` Local Obstacle Trigger Check (`state_machine.py` $\rightarrow$ `local_avoidance.py`)**: When not kidnapped and in an active driving mode, `local_avoider.should_activate(sensor_data)` inspects the horizontal proximity sensors (`prox_horizontal`):
  - If an unexpected obstacle is detected (`True`), the mode switches to **`[5]` `Mode.LOCAL_AVOIDANCE`**.
  - If avoidance just finished (`False` while in `Mode.LOCAL_AVOIDANCE`), the mode switches back to **`[4]` `Mode.PATH_FOLLOWING`** and calls `path_follower.reset(self._current_state)` in `path_following.py` so the robot targets the nearest upcoming waypoint rather than backtracking.

- **`[4]` Following the Global Path (`Mode.PATH_FOLLOWING` $\rightarrow$ `path_following.py`)**: Calls `path_follower.next(self._current_state, sensor_data.dt)`, which computes the motor `Command` toward the current waypoint and a boolean `goal_reached`. If `goal_reached` is `True`, the state machine transitions to **`[8]` `Mode.GOAL_REACHED`**.

- **`[5]` Avoiding Unmapped Obstacles (`Mode.LOCAL_AVOIDANCE` $\rightarrow$ `local_avoidance.py`)**: Calls `local_avoider.avoid(self._current_state, sensor_data)` to generate motor commands that contour around the sudden obstacle until `should_activate()` returns `False`.

- **`[6]` Halting While Kidnapped (`Mode.KIDNAPPED`)**: Returns `COMMAND_KIDNAPPED` (stops both motors and sets the Thymio top LEDs to **red**) while waiting for the robot to be placed back on the ground.

- **`[7]` Recovery & Re-Planning After Kidnapping (`Mode.RESTART` $\rightarrow$ `pose_estimation.py`, `utils.py`, `path_planning.py`, `path_following.py`)**:
  1. Verifies that a valid camera pose with heading (`sensor_data.pose_from_camera`) is available; if not, temporarily returns `COMMAND_KIDNAPPED` and waits for the next frame.
  2. Resets the particle filter cloud around the new camera pose via `pose_estimator.reset(cam)`.
  3. Converts the new position to a grid cell via `utils.cm_to_cell_index()` and updates `self._map.start_state`.
  4. Calls `path_planner.plan()` to generate a fresh global `Path` from the new location to the fire. (If planning fails, transitions to **`[9]` `Mode.ERROR`**.)
  5. Loads the new path into `path_follower.setup(path)`, transitions back to **`[4]` `Mode.PATH_FOLLOWING`**, and returns `COMMAND_RESTART` (**blue** LEDs for one step).

- **`[8]` Fire Reached (`Mode.GOAL_REACHED`)**: Returns `COMMAND_GOAL_REACHED` (stops motors and sets top LEDs to **green**). `main.py` detects this terminal mode and keeps the robot stopped.

- **`[9]` Error State (`Mode.ERROR`)**: Triggered if re-planning fails or an invalid mode is encountered; returns `COMMAND_ERROR` (stops motors and sets top LEDs to **purple**).
