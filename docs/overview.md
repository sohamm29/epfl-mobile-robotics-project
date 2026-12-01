# Codebase & Architecture Overview

This document provides a high-level overview of the **Sauvabelin** codebase, illustrating how the individual Python modules in `src/` connect and how data flows from offline calibration to the real-time 10 Hz control loop.

> [!NOTE]
> This page focuses strictly on **file connections and execution flows** without diving into internal algorithms. Each core module has its own dedicated documentation file for in-depth theory and implementation details:
>
> - [map_handling.md](./map_handling.md) — `map_camera_calibrator.py` & `map_handler.py`
> - [path_planning.md](./path_planning.md) — `path_planning.py`
> - [pose_estimation.md](./pose_estimation.md) — `pose_estimation.py`
> - [path_following.md](./path_following.md) — `path_following.py`
> - [local_avoidance.md](./local_avoidance.md) — `local_avoidance.py`
> - [state_machine.md](./state_machine.md) — `state_machine.py`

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
stateDiagram-v2
    direction TB

    state "Offline Prerequisite (Run in Advance)" as OfflinePrep {
        S0: "[0] map_camera_calibrator.py\nCapture ChArUco board & compute distortion"
        CFG: "config.yaml / config.py\nStore camera_matrix & dist_coeff"
        S0 --> CFG: "_save_calibration()"
    }

    state "main.py — Initialization" as Init {
        S1: "[1] main.py : setup_robot()\nConnect Thymio (tdmclient), register & compile\ncustom 'actuate' event, instantiate modules"
        S2: "[2] map_handler.py : MapHandler.__init__()\nLoad calibration & build undistort rectify maps"
        S1 --> S2: "Instantiate modules"
    }

    CFG --> S2: "load_calibration()"

    state "main.py — 10 Hz Camera & Control Loop (Every 100 ms)" as MainLoop {
        S3: "[3] main.py : Frame Acquisition (10 Hz)\ncam.read() every ~100 ms"
        S4: "[4] map_handler.py : Frame Processing\nundistort(frame) -> warp() -> get_robot_state()"
        S5: "[5] visualizer.py : Live GUI Display\nrender() & show() (Camera, Warped, Map+Path, Particles)"

        S3 --> S4: "Raw frame"
        S4 --> S5: "Undistorted & warped frames + camera State"

        state "On 'm' Key Pressed — Offline Map & Path Generation" as OfflineLoop {
            S6: "[6] map_handler.py : generate()\nDetect 4 corner ArUco tags, warp ROI,\nextract obstacles, start & fire goal -> Map"
            S7: "[7] path_planning.py : plan()\nCompute global path on occupancy grid -> Path"
            S6 --> S7: "Map"
        }

        S5 --> S6: "Key 'm' pressed (offline_loop)"

        state "Online Loop (Once Map, Path & Robot Tag Ready)" as OnlineLoop {
            S8: "[8] Lazy Init (First valid online frame)\npose_estimation.py : PoseEstimator(camera_state)\npath_following.py : path_follower.setup(path)\nstate_machine.py : StateMachine(...)"
            S9: "[9] utils.py : read_sensor_data()\nBundle Thymio prox, ground, motor speeds,\ndt & camera State -> SensorData"
            S10: "[10] state_machine.py : step(sensor_data)\nCoordinate pose_estimation, local_avoidance,\npath_following & path_planning -> Command"
            S11: "[11] utils.py : apply_command()\nSend 'actuate' event (motor speeds + top LEDs)\nto Thymio & yield 10 ms to tdmclient"

            S8 --> S9: "Initialized"
            S9 --> S10: "SensorData"
            S10 --> S11: "Command"
        }

        S7 --> S8: "Map & Path ready"
        S5 --> S9: "Next 100 ms tick (already initialized)"
        S11 --> S3: "Next 10 Hz cycle"
    }

    S2 --> S3: "Enter while True loop"
```

### Step-by-Step Storytelling of the System Flow

- **`[0]` Advance Camera Calibration (`map_camera_calibrator.py` $\rightarrow$ `config.yaml`)**: Run separately in advance (`uv run src/map_camera_calibrator.py`). It captures multiple views of a ChArUco calibration board, calculates the intrinsic camera matrix and lens distortion coefficients, and writes them to `config.yaml` (loaded by `config.py`).
- **`[1]` Robot & Custom Event Setup (`main.py`)**: Launching `main.py` calls `setup_robot()`, which connects to the Thymio via `tdmclient`, decreases the client sleep interval so the loop easily keeps up with the 10 Hz camera feed, registers and compiles the custom Aseba `actuate` event (for setting left/right motor targets and top RGB LEDs in one event), and waits for the onboard sensor variables (`prox.horizontal`, `prox.ground.delta`, `motor.left.speed`, `motor.right.speed`) to populate.
- **`[2]` Module Instantiation & Calibration Loading (`main.py` $\rightarrow$ `map_handler.py`)**: `main.py` instantiates `MapHandler`, `PathPlanner`, `PathFollower`, and `LocalAvoider`. Inside `MapHandler.__init__()`, `MapCameraCalibrator().load_calibration()` retrieves the saved calibration from `config.py` and precomputes the OpenCV undistortion maps.
- **`[3]` 10 Hz Camera Frame Acquisition (`main.py`)**: The main loop runs at the camera refresh rate of **10 Hz (once every 100 ms)**, reading a new raw frame via `cam.read()`.
- **`[4]` Undistortion, Warping & Camera Pose Extraction (`map_handler.py`)**: Every frame is passed through `map_handler.undistort(frame)` (using the pre-calibrated parameters from `[0]`) and `map_handler.warp(undistorted_frame)` (once the map transform exists). If a map is active, `map_handler.get_robot_state()` locates the robot's ArUco tag (or white blob fallback) via `utils.get_aruco_tag()`.
- **`[5]` Live Visualization (`visualizer.py` $\leftarrow$ `map_handler.py`, `path_planning.py`, `pose_estimation.py`)**: `main.py` calls `visualise()`, which collects annotated images from `map_handler.annotate_tags()`, `map_handler.display()`, `path_planner.display()`, and `pose_estimator.display()`, then passes them to `visualizer.render()` and `visualizer.show()`.
- **`[6]` Map Generation on `'m'` Keystroke (`main.py` $\rightarrow$ `map_handler.py`)**: Pressing `'m'` triggers `offline_loop()`. `map_handler.generate()` locates the 4 corner ArUco markers, initializes the perspective warp matrix, builds the padded & dilated occupancy grid, and detects the robot start cell and fire goal cell to produce a `Map` object.
- **`[7]` Global Path Planning (`main.py` $\rightarrow$ `path_planning.py`)**: Immediately after map generation, `offline_loop()` passes the `Map` to `path_planner.plan()`, which computes and returns the global `Path` waypoints from start to fire.
- **`[8]` Online Pipeline Lazy Initialization (`main.py` $\rightarrow$ `pose_estimation.py`, `path_following.py`, `state_machine.py`)**: On the first frame after `Map` and `Path` exist and the robot's ArUco tag is visible (providing position and heading), `main.py` initializes `PoseEstimator(init_state=camera_state)`, calls `path_follower.setup(path)`, and constructs the `StateMachine` with references to all module instances.
- **`[9]` Sensor Data Packaging (`main.py` $\rightarrow$ `utils.py` $\rightarrow$ `data_types.py`)**: On each 100 ms tick, `main.py` computes the elapsed step time `dt` and calls `utils.read_sensor_data()`, packaging the Thymio's live onboard variables and the overhead camera `State` into a `SensorData` object.
- **`[10]` State Machine Step (`main.py` $\rightarrow$ `state_machine.py`)**: `main.py` calls `state_machine.step(sensor_data)`, which coordinates the estimation, navigation, and avoidance modules (detailed in Section 3 below) and returns a `Command` (left/right motor speeds and LED color) along with any updated `Path`.
- **`[11]` Command Actuation (`main.py` $\rightarrow$ `utils.py` $\rightarrow$ Thymio)**: `utils.apply_command(node, cmd)` fires the custom `actuate` event to the Thymio robot, and `await client.sleep(LOOP_SLEEP)` yields briefly so `tdmclient` refreshes incoming sensor readings before the next 100 ms frame arrives.

---

## 3. State Machine Flow Diagram (`state_machine.py`)

Once `main.py` calls `state_machine.step(sensor_data)` every 100 ms, `state_machine.py` acts as the central orchestrator. It does not perform low-level filtering, planning, or motor control itself; instead, it transitions between operating modes (`Mode` enum in `data_types.py`) and delegates work to the specialized module files.

```mermaid
stateDiagram-v2
    direction TB

    [*] --> TickStart: "main.py calls state_machine.step(sensor_data) at 10 Hz"

    state "Per-Step Guard & Pose Update (Every 100 ms)" as TickStart {
        SM1: "[1] pose_estimation.py (if in PATH_FOLLOWING or LOCAL_AVOIDANCE)\npose_estimator.move(left_speed, right_speed, dt)\npose_estimator.sense(sensor_data)\ncurrent_state = pose_estimator.get_estimate()"
        SM2: "[2] Kidnapping Check — pose_estimation.py\npose_estimator.is_kidnapped(current_state, sensor_data)"
        SM3: "[3] Obstacle Check — local_avoidance.py\nlocal_avoider.should_activate(sensor_data)"

        SM1 --> SM2: "Updated State"
        SM2 --> SM3: "Not kidnapped"
    }

    state "[4] Mode.PATH_FOLLOWING\npath_following.py : path_follower.next(current_state, dt)\nOutputs motor Command & goal_reached flag" as PF
    state "[5] Mode.LOCAL_AVOIDANCE\nlocal_avoidance.py : local_avoider.avoid(current_state, sensor_data)\nOutputs obstacle-contouring motor Command" as LA
    state "[6] Mode.KIDNAPPED\nOutputs COMMAND_KIDNAPPED (Motors = 0, Red LEDs)\nWaits until ground sensors detect floor again" as KID
    state "[7] Mode.RESTART\npose_estimation.py : pose_estimator.reset(camera_pose)\nutils.py : cm_to_cell_index() -> update map.start_state\npath_planning.py : path_planner.plan(map)\npath_following.py : path_follower.setup(new_path)\nOutputs COMMAND_RESTART (Motors = 0, Blue LEDs)" as RST
    state "[8] Mode.GOAL_REACHED\nOutputs COMMAND_GOAL_REACHED (Motors = 0, Green LEDs)\nmain.py halts robot at fire goal" as GOAL
    state "[9] Mode.ERROR\nOutputs COMMAND_ERROR (Motors = 0, Purple LEDs)\nmain.py halts robot" as ERR

    SM3 --> PF: "should_activate() == False"
    SM3 --> LA: "should_activate() == True"

    PF --> LA: "should_activate() == True\n(Sudden obstacle detected)"
    LA --> PF: "should_activate() == False\nCalls path_follower.reset(current_state)"

    SM2 --> KID: "is_kidnapped() == True\n(Robot lifted from ground)"
    PF --> KID: "is_kidnapped() == True"
    LA --> KID: "is_kidnapped() == True"

    KID --> RST: "is_kidnapped() == False\n(Robot placed back on map)"
    RST --> KID: "No camera pose with heading yet\n(Returns COMMAND_KIDNAPPED)"
    RST --> PF: "New Path generated & loaded"
    RST --> ERR: "path_planner.plan() fails"

    PF --> GOAL: "goal_reached == True"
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
