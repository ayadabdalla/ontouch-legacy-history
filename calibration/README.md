# Calibration

Hand-eye calibration tools for estimating robot-camera extrinsic transforms. Supports **stationary cameras** and **hand-mounted (wrist) cameras**.

Compatible with both **AprilGrid** and **Kalibr** calibration targets — they share the same board structure and detection pipeline.

---

## Quick Start

### Prerequisites

The robot must be powered on and the RPC server must be running at the IP set in `robot_url`. The robot must support a **guiding mode** (e.g. the Franka Research 3) so it can be moved by hand during data collection.

### 1. Configure the collection script

Edit `calibration/conf/kalibr.yaml` before running anything:

```yaml
camera: realsense        # or "orbbec"
serial: ...              # camera serial number
robot_url: ...           # RPC endpoint
target_type: aprilgrid
cols: 6
rows: 6
size: 0.088              # tag size in metres
tag_spacing: 0.3
exposure: ...            # critical for board detection — see Troubleshooting
data_directory: calibration/data/<camera_name>/   # where pose pairs are saved
```

### 2. Collect calibration data

```bash
python calibration/kalibr_detector.py
```

The Franka Research 3 enters guiding mode — move it manually to different poses while keeping the calibration board in the camera's view. Pose pairs are saved automatically whenever the robot is held still.

### 3. Configure the optimizer

Edit `calibration/conf/camera_extrinsics_optimizer.yaml`:

```yaml
camera_name: d405_hand_mounted      # identifies this camera in all output filenames
pose_pairs_directory: /path/to/data/  # folder containing detected board poses in camera coordinates and matched robot TCP poses
```

`camera_name` must match the folder used in `data_directory` above — this is how you retrieve the correct calibration files later.

### 4. Run the optimizer

```bash
# Wrist-mounted camera
python calibration/scripts/robot_base_moving_camera_hand_eye_optimization.py

# Stationary camera
python calibration/scripts/robot_base_fixed_camera_hand_eye_optimization.py
```

Output transform matrices are saved as `.npy` files under `calibration/data/<camera_name>/`.

---

## Documentation

### Overview

This folder contains two independent tools and a set of optimization scripts:

- **`kalibr_detector.py`** — interactive data collection for hand-eye calibration. The robot is guided manually and pose pairs are recorded.
- **`conical_scan_with_kalibr.py`** — automated conical scan for multi-view reconstruction. The robot moves autonomously through a trajectory; not specific to calibration.
- **`scripts/`** — optimization scripts that consume the data collected by `kalibr_detector.py` and solve for camera extrinsics.

---

### Directory Structure

```
calibration/
├── kalibr_detector.py             # Interactive calibration data collection
├── conical_scan_with_kalibr.py    # Automated conical scan for multi-view reconstruction
├── conf/
│   ├── kalibr.yaml                          # Collection config (camera, robot, board)
│   └── camera_extrinsics_optimizer.yaml     # Optimizer config (camera name, scan path)
└── scripts/                       # Hand-eye calibration optimizers
```

---

### Requirements

**Python packages:**
```
pyrealsense2
apriltag
opencv-python
numpy
scipy
omegaconf
```

**Hardware:**
- Robot: Franka Research 3 (guiding mode is specific to this robot)
- Camera: tested with Intel RealSense D405, RealSense D435, and Orbbec Femto Bolt
- Robot connected via RPC
- Printed calibration board (AprilGrid or Kalibr) — 6×6 tags, 88 mm tag size, 0.3 spacing ratio

---

### Robot and Camera Setup

On startup, the Franka Research 3 is put into **guiding mode** automatically, which allows the arm to be moved by hand with minimal resistance. This mode is specific to the FR3 — if using a different robot, manual pose positioning would need to be handled differently.

---

### Data Collection (`kalibr_detector.py`)

Starts a live detection loop:
- Continuously captures frames from the camera
- Detects the calibration board in each frame
- When the robot is **not fluctuating** (all joint velocities < 0.02 rad/s) and a board is detected in the camera's view, saves:
  - Camera-to-board transform (`image_transform_<timestamp>.npy`)
  - Robot TCP pose in base frame (`pose_<timestamp>.npy`)

Data is written to the directory set in `data_directory` in `conf/kalibr.yaml`.

Collect at least 20–30 varied poses for a well-conditioned calibration.

---

### Conical Scan (`conical_scan_with_kalibr.py`)

A general-purpose tool for multi-view RGB-D capture. The robot autonomously moves through a conical trajectory (varied orientations around a fixed point) and captures one aligned RGB-D frame per pose. Not specific to hand-eye calibration.

---

### Optimization (`scripts/`)

Both optimizers read from `calibration/conf/camera_extrinsics_optimizer.yaml` and use a two-pass nonlinear least-squares solver (SciPy). The second pass is seeded from the first-pass result for refinement. Position errors are weighted at 50× relative to rotation errors, and quaternion normalization is enforced as a constraint.

#### Wrist-mounted camera (`scripts/robot_base_moving_camera_hand_eye_optimization.py`)

Reads `image_transform_*.npy` and `pose_*.npy` pairs. Solves for:

| Transform | Meaning |
|-----------|---------|
| `hand_T_camera` | TCP frame → camera frame |
| `robot_T_marker` | Robot base frame → marker board frame |

Output in `calibration/data/<camera_name>/`:
- `hand_T_camera_transform_<camera_name>_fr4.npy`
- `robot_T_marker_transform_<camera_name>_fr4.npy`

#### Stationary camera (`scripts/robot_base_fixed_camera_hand_eye_optimization.py`)

Reads matched pairs of `image_transform_*.npy` and `pose_*.npy`. Solves for:

| Transform | Meaning |
|-----------|---------|
| `robotbase_camera` | Robot base frame → camera frame |
| `tcp_marker_board` | TCP frame → marker board frame |

Output in `calibration/data/<camera_name>/`:
- `robotbase_camera_transform_<camera_name>_fr4.npy`
- `tcp_marker_board_transform_<camera_name>_fr4.npy`

---

### Calibration Board Specification

| Parameter | Value |
|-----------|-------|
| Target type | AprilGrid / Kalibr |
| Grid | 6 columns × 6 rows |
| Tag size | 88 mm |
| Tag spacing | 0.3 × tag size |

If you reprint the board at a different scale, update `size` in `conf/kalibr.yaml`.

---

## Troubleshooting

**Board not being detected**
Camera exposure has a large impact on tag detection. If the board is visible in the live feed but no tags are detected, adjust the `exposure` value in `conf/kalibr.yaml`. Overexposed or underexposed images are the most common cause of detection failures.

**No poses being saved during data collection**
Poses are only recorded when the robot is not fluctuating. After moving to a new pose, hold the arm completely still — even small tremors in the joints will prevent saving. Wait for the live window to show a detection result before moving on.

**Calibration board must stay fixed throughout the recording**
The board must be rigidly attached to a single point on the robot (or in the scene) for the entire recording session. Any movement of the board between poses invalidates the assumption that all observations share the same board-to-robot transform, and will lead to high optimizer residuals.

**Not enough poses / poor pose diversity**
The number of recorded poses matters less than their diversity. A large set of similar poses (e.g. only translations with no orientation change) will produce a poorly conditioned problem even if the count is high. Make sure poses span a wide range of orientations, not just positions. If the optimizer converges to a wrong solution, collect more poses with greater variety rather than simply collecting more of the same.

**High optimizer residuals**
This is almost always caused by one of the above — poor detections due to exposure, accidental robot movement during saving, a board that shifted between poses, or insufficient pose diversity. Re-collect the data rather than re-running the solver.

---

## Testing

Use `scripts/test_calibration.py` to verify the calibration result independently before relying on it. The script:

1. Loads the saved transform from `calibration/data/<camera_name>/`
2. Captures a live RGB-D frame from the RealSense camera
3. Builds a point cloud from the depth image using the camera intrinsics
4. Applies the calibration transform to bring the point cloud into the robot base frame
5. Renders the result alongside the robot coordinate frame using Open3D

Before running, edit `calibration/conf/test_calibration.yaml`:

```yaml
camera_name: d405_hand_mounted   # must match the name used during calibration
serial: ...                      # camera serial number
```

If the calibration is correct, the point cloud should be geometrically consistent with the robot's physical workspace.

```bash
python calibration/scripts/test_calibration.py
```

