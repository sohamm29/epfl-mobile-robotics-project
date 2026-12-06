# Pose estimation

## Goal
Estimate the robot's pose (x, y in cm and heading in degrees) at every control step (10 Hz). The estimate has to stay usable when the camera is hidden for a few seconds, and it has to recover when the robot is kidnapped.

## Frame
- x points right and y points down, in cm, starting from the top-left inner corner of the map (same frame as the camera image).
- Heading is in degrees: 0 = up (north), clockwise is positive, range (−180°, 180°].

## Method: particle filter
The pose is represented by **500 particles**. Each particle is one possible pose, and each has a weight.

### 1. Initialisation (`reset`)
At the start, the camera sees the robot's ArUco tag. The particles are spread around that pose with a Gaussian (σ = 1 cm for position, 3° for heading), and all weights are equal.

### 2. Prediction with odometry (`move`)
Each step, every particle is moved using the measured wheel speeds:
- v = ½ (left + right) · v_coef and ω = (left − right) · w_coef, with the coefficients from our calibration.
- Position is integrated with the **midpoint method** (the heading halfway through the step), which is more accurate on curves.

The odometry is not perfect, so the particles are given noise that comes from our odometry tests:
- each particle has its own calibration error on v (σ = 4%) and on ω (σ = 12%)
- there is a small random heading drift that grows with the distance driven (≈ 2.5° over 30 cm)

This makes the cloud spread over time in the same way the real error grows.

### 3. Correction with the camera (`sense`)
When the camera gives a pose, each particle's weight is multiplied by the likelihood of that measurement (a Gaussian on the position and heading error), and then the weights are normalised. This is computed in log form to avoid numerical underflow.

**When the camera is hidden, this step is skipped.** The filter then runs on odometry only, and the cloud grows to show that it is less certain.

### 4. Resampling
When too few particles carry most of the weight (effective sample size 1/Σw² < N/2), the particles are resampled with **systematic resampling**: particles with a high weight are duplicated and those with a low weight are dropped. A small jitter is added afterwards so the copies don't stay identical.

### 5. Estimate (`get_estimate`)
The final pose is the weighted mean of the particles. The heading uses a circular mean so that values around ±180° are averaged correctly.

## Kidnapping
Kidnapping is detected with the **ground sensors**. On the map, even the black areas read above 100, while a lifted robot reads about 0. The robot counts as kidnapped when both sensors read below **50** for **3 consecutive steps** (0.3 s), so a short dark spot on the ground doesn't trigger it.

While it is kidnapped, the robot stops. Once it is put back down, the filter is **reset around the new camera pose** and the path is planned again.

## Results
- **Odometry calibration:** the run-to-run error was about 4% on distance and 8–13% on rotation. This is what we used for the particle noise.
- **Simulated test** (`sandbox/particle_filter/pf_test.ipynb`): the camera was hidden for 12 s and the odometry had a 9% error. The error stayed below **3 cm**, and it dropped back to about **0.3 cm** once the camera was visible again.

## Parameters
All parameters are in `src/config.yaml`, under `particle_filter` and `kidnapping`.

- **`n_particles` = 500**: enough to cover the cloud after a few seconds without the camera, and still fast at 10 Hz because the update is vectorised in numpy.
- **`init_pos_std_cm` = 1 cm, `init_heading_std_deg` = 3°**: the start pose comes from the camera, so the starting cloud is as uncertain as one camera measurement.
- **`v_scale_std` = 0.04**: from the odometry tests, where the distance error had a spread of about 3.3%, rounded up to 4%.
- **`w_scale_std` = 0.12**: from the odometry tests, where the rotation error was 8–13%, so we took 12%.
- **`drift_deg_per_sqrt_cm` = 0.45**: in the straight-line test the robot turned −2.5° over 32 cm. 
- **`camera_pos_std_cm` = 1 cm, `camera_heading_std_deg` = 3°**: measured with the camera (the spread of the ArUco pose and heading).
- **Resampling threshold, ESS < N/2**: standard rule. We resample only when the weights become uneven, so the particles don't lose diversity for nothing.
- **`resample_pos_std_cm` = 0.2 cm, `resample_heading_std_deg` = 0.5°**: after resampling, duplicated particles are identical, and they stay identical while the robot is stopped. A small jitter keeps diversity. It is about 5× smaller than the camera noise, so it only increases the spread by 1–2%.
- **`ground_threshold` = 50**: from the ground sensor test. On the map, even black reads > 100, while a lifted robot reads ≈ 0. 50 is in between, with a margin on both sides.
- **`min_lifted_steps` = 3**: 3 × 0.1 s = 0.3 s, which ignores single noisy readings but still reacts quickly.
