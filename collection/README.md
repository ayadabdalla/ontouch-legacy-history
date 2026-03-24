# Collection

Interactive multi-modal data collection controller for robot manipulation tasks. Streams and records synchronized RGB-D images, tactile sensor data, robot kinematics, and object segmentation masks during manipulation teleoperated via keyboard and mouse.

---

## Quick Start

### Prerequisites

- Franka Research 3 powered on, RPC server running
- Config file present at `collection/config/interactive_controller_cfg.yaml`

Only connect the hardware you intend to use:
- **Orbbec** and **RealSense** cameras are controlled by `enable_orbbec` and `enable_realsense` flags in the config.
- **Individual RealSense cameras** are controlled by which serials are listed in `REALSENSE_SERIALS` — remove an entry to skip that camera.
- **DIGIT sensors** have no enable flag; they are controlled by the `DIGIT_SERIALS` list — leave it empty to use none.

ML models (SAM2, SAM3D, pose tracker, force controller) each have their own `enable_*` flag and can be turned off independently if you want to record raw sensor data without running inference.

### Configure

Edit `collection/config/interactive_controller_cfg.yaml` — at minimum set:

```yaml
robot_url: ...                   # RPC endpoint
DIGIT_SERIALS: [serial1, serial2]
REALSENSE_SERIALS:
  rs_D435: "..."
  rs_D405: "..."
save_dir: ...                    # where recordings are saved
object_name: ...                 # used to name the output folder
gt_mesh_path: ...                # path to ground truth object mesh (for pose tracking)
CAMERA_EXTRINSICS_PATHS:
  orbbec: ...                    # path to the .npy transform produced by the calibration pipeline
  rs_D435: ...
  rs_D405: ...
```

Camera extrinsics are the 4×4 camera-to-robot transform matrices produced by the `calibration/` pipeline. Run calibration first and point these paths to the corresponding `*_fr<N>.npy` output files (where `fr` stands for Franka and `N` is the robot number). If a path is missing or invalid, the controller falls back to an identity transform — the camera will still stream but 3D pose overlays and click-to-move will not be accurate.

### Run

```bash
python collection/scripts/robot_3d_interactive_control_cv2.py
```

---

## Documentation

### Overview

The controller runs a continuous frame acquisition loop that:

1. Captures aligned RGB-D from up to 3 cameras and tactile frames from 2 DIGIT sensors
2. Runs real-time ML inference — SAM2 segmentation, 6D object pose tracking, SAM3D reconstruction
3. Displays live feeds with overlays (segmentation mask, 3D pose axes, instructions)
4. Accepts keyboard and mouse input for robot teleoperation and annotation
5. Records all sensor streams and model outputs to compressed NPZ files

---

### Directory Structure

```
collection/
├── config/
│   └── interactive_controller_cfg.yaml   # main config
└── scripts/
    ├── robot_3d_interactive_control_cv2.py      # main controller
    └── playground/
        ├── robot_3d_interactive_control_cv2_test1.py  # variant without SAM3D
        └── test.py                                     # legacy single-camera version
```

---

### Hardware

| Device | Interface | Purpose |
|--------|-----------|---------|
| Franka Research 3 | RPC | Robot teleoperation, pose/joint/gripper readout |
| Orbbec Femto Bolt | USB | RGB-D stream |
| Intel RealSense D435 | USB | RGB-D stream |
| Intel RealSense D405 | USB | RGB-D stream |
| DIGIT ×2 | USB | Tactile sensor frames |

All hardware can be selectively enabled/disabled via feature flags in the config.

---

### Configuration

All parameters are loaded from `collection/config/interactive_controller_cfg.yaml`. Key sections:

**Hardware connections:**
```yaml
robot_url: ...
DIGIT_SERIALS: [serial1, serial2]
REALSENSE_SERIALS:
  rs_D435: "..."
  rs_D405: "..."
```

**Camera calibration:**
```yaml
CAMERA_INTRINSICS:
  orbbec:   {fx: ..., fy: ..., cx: ..., cy: ...}
  rs_D435:  {fx: ..., fy: ..., cx: ..., cy: ...}
  rs_D405:  {fx: ..., fy: ..., cx: ..., cy: ...}
CAMERA_RESOLUTIONS:
  orbbec:   [width, height]
  rs_D435:  [width, height]
  rs_D405:  [width, height]
CAMERA_EXTRINSICS_PATHS:
  orbbec:   path/to/orbbec_transform.npy      # 4×4 camera-to-robot matrix
  rs_D435:  path/to/rs_D435_transform.npy
  rs_D405:  path/to/rs_D405_transform.npy
MIN_DEPTH:  {orbbec: ..., rs_D435: ..., rs_D405: ...}   # mm
MAX_DEPTH:  {orbbec: ..., rs_D435: ..., rs_D405: ...}   # mm
```

**Models:**
```yaml
gt_mesh_path: ...
sam2_cfg:
  model_cfg: ...
  checkpoint: ...
sam3_cfg:
  sam3d_pipeline_cfg: ...
cotracker_cfg:
  step: 3
```

**Recording:**
```yaml
save_dir: ...
object_name: Strawberry    # output folder: Strawberry_0, Strawberry_1, ...
enable_recording: true
```

**Feature flags** (set to `false` to disable components):
```yaml
enable_3D_pose_tracker: true
enable_recording: true
enable_realsense: true
enable_orbbec: true
enable_sam2: true
enable_force_controller: true
enable_reconstruction_viewer: true
enable_sam3d: true
```

**Teleoperation step sizes:**
```yaml
CONTROL_INCREMENT: 0.005      # metres per keypress
ROTATION_INCREMENT: 0.05      # radians per keypress
GRIPPER_INCREMENT: 0.05
```

---

### Keyboard Controls

#### Robot movement
| Key | Action |
|-----|--------|
| `W / S` | Move +Y / −Y |
| `A / D` | Move −X / +X |
| `Q / Z` | Move +Z / −Z |
| `I / K` | Rotate +Z / −Z |
| `J / L` | Rotate −Y / +Y |
| `U / O` | Rotate +X / −X |
| `[ / ]` | Decrease / increase position step |
| `' / ;` | Decrease / increase rotation step |
| `, / .` | Decrease / increase gripper step |
| `0` | Reset all step sizes to default |
| `ESC` | Home robot |

#### Gripper
| Key | Action |
|-----|--------|
| `T / R` | Open / close (incremental) |
| `B / N` | Open / close (full) |

#### Cameras
| Key | Action |
|-----|--------|
| `1 / 2 / 3` | Switch active camera (Orbbec / RS_D435 / RS_D405) |

#### Segmentation & tracking
| Key | Action |
|-----|--------|
| `V` | Toggle SAM2 segmentation mode (then click to set prompt) |
| `X` | Toggle segmentation overlay display |
| `M` | Move robot to mask centroid |
| `C` | Start / reset CoTracker point tracking |
| `P` | Pause / resume CoTracker |
| `9` | Pick reference indices from 3D geometry |
| `Y` | Pick reference indices from rendered image |
| `4 / 5` | Set RoMa image A / B |
| `6` | Run RoMa feature matching |
| `7` | Show RoMa matches |
| `8` | Push RoMa matches to pose tracker |

#### Guiding mode
| Key | Action |
|-----|--------|
| `G / H` | Enable / disable guiding mode |

#### Force control
| Key | Action |
|-----|--------|
| `F` | Start force control mode (background thread) |
| `S` | Stop force control, return to normal mode |

#### General
| Key | Action |
|-----|--------|
| `E` | Quit and save recordings |

#### Mouse
- **Left click** in segmentation mode: add foreground point prompt to SAM2
- **Left click** in normal mode: deproject pixel to 3D and move robot to that position

---

### Recorded Data

Recordings are saved as compressed NPZ files to:
```
{save_dir}/{object_name}_{index}/recording_{timestamp}.npz
```

The index auto-increments if a recording already exists in the folder.

**Per-frame arrays:**

| Key | Shape | Description |
|-----|-------|-------------|
| `timestamps` | `(N,)` | Unix timestamps |
| `robot_poses` | `(N, 4, 4)` | TCP pose in robot base frame |
| `robot_joint_states` | `(N, 7)` | Joint angles |
| `gripper_widths` | `(N,)` | Gripper width 0–1 |
| `gripper_state` | `(N,)` | Open/closed bool |
| `active_camera` | `(N,)` | Name of active camera per frame |
| `orbbec_color_images` | `(N, H, W, 3)` | BGR uint8 |
| `orbbec_depth_data` | `(N, H, W)` | uint16 depth |
| `rsD435_color_images` | `(N, H, W, 3)` | RGB uint8 |
| `rsD435_depth_data` | `(N, H, W)` | uint16 depth |
| `rsD435_depth_scale` | `(N,)` | Depth scale (units per metre) |
| `rsD405_color_images` | `(N, H, W, 3)` | RGB uint8 |
| `rsD405_depth_data` | `(N, H, W)` | uint16 depth |
| `rsD405_depth_scale` | `(N,)` | Depth scale (units per metre) |
| `digit1_frames` | `(N, H, W, 3)` | Tactile sensor 1 |
| `digit2_frames` | `(N, H, W, 3)` | Tactile sensor 2 |
| `segmentation_masks` | `(N,)` | Dict per frame: `{camera_name → binary mask}` |
| `segmentation_points` | `(N,)` | Dict per frame: `{camera_name → [(x, y)]}` |
| `reconstructor_output` | `(N,)` | Dict per frame: `{camera_name → pose data}` |
| `sam3d_outputs` | `(N,)` | Dict per frame: `{camera_name → reconstruction}` |

**Metadata** (single dict in the NPZ):
```python
{
    "total_frames": int,
    "recording_duration": float,   # seconds
    "cameras_used": [str],
    "realsense_serials": dict
}
```

**Force mode** additionally saves:
- `force_logs` — list of force log entries
- `sparsh_tactile_images` — processed tactile images from the force model
- A separate JSON file: `recording_{timestamp}_force_logs_{timestamp}.json`

---

### ML Models

| Model | Purpose | Trigger |
|-------|---------|---------|
| **SAM2** | Streaming object segmentation | Mouse click sets initial prompt; propagates each frame |
| **OnlineObjectReconstructor** | 6D object pose tracking | Runs every frame per camera |
| **SAM3D** | 3D object reconstruction | Runs every frame (D405) |
| **CoTracker** | Sparse point tracking | `C` key |
| **RoMa** | Dense feature matching between two frames | `4/5/6` keys |
| **Sparsh / force estimator** | Tactile force estimation | `F` key |

---

## Visualization and Debugging

### OpenCV Windows

The controller opens several OpenCV windows simultaneously:

| Window | Content |
|--------|---------|
| `Robot Interactive Controller` | Active camera feed with instruction overlay and robot status (position, gripper, mode) |
| `Depth View` | Depth frame colourised with JET colormap, clipped to `MIN_DEPTH`/`MAX_DEPTH` |
| `Segmentation View` | Active camera feed with SAM2 mask overlay and 3D pose axes projected onto the image |
| `Orbbec Camera` | Dedicated Orbbec feed (when enabled) |
| `RealSense <name>` | Dedicated feed per RealSense camera (when enabled) |
| `Digit 1 / Digit 2` | Raw tactile sensor frames |

The `Segmentation View` window is the most useful for debugging — it shows the SAM2 mask, the projected 3D pose axes, and updates every frame. If the axes are misaligned with the object, the calibration extrinsics are likely off.

---

### Open3D Reconstruction Viewer

When `enable_reconstruction_viewer: true`, a separate Open3D window opens alongside the OpenCV windows. It shows two point clouds updated in real time:

- **Green** — the reference (GT mesh transformed by the estimated pose)
- **Orange** — the live observation point cloud from the active camera

This viewer is the primary tool for debugging the ICP-based pose tracker. If the green and orange clouds are well-aligned, the pose estimate is good. If they diverge, the tracker has lost the object — usually because the segmentation mask is wrong or the object moved out of the depth range.

The viewer is bound to the first enabled camera only. Enable it via `enable_reconstruction_viewer: true` in the config.

---

## Troubleshooting

**SAM2 segmentation drifts, freezes, or latches onto the wrong object**
SAM2 can go wrong in two related ways:

- **Frozen mask**: if the object leaves the camera view, the model may keep outputting the last known mask rather than clearing it — the mask will appear stuck or drifting even though the object is gone.
- **Drift to a distractor**: if the scene contains objects with similar shape, colour, or texture, the segmentation can shift to the wrong object — especially after occlusion or when the target briefly leaves the frame.

Fix: re-click on the correct object (`V` to enter segmentation mode, then left-click) to reset the prompt. This is the only way to recover from either stuck state.

To reduce how often this happens: keep the object in view throughout the recording and minimise visually similar distractors in the scene.

**3D pose tracking is wrong or shows no result**
The ICP-based pose tracker (`OnlineObjectReconstructor`) uses the SAM2 segmentation mask to isolate the object's point cloud before running optimization. If the mask is incorrect, frozen, or missing, the tracker operates on the wrong region and will produce an unreliable pose. When the optimization fails entirely it returns an identity matrix (no detection), and the pose overlay is skipped. Fix the segmentation first before relying on the 3D pose output.

**SAM3D is slow — the controller freezes during prediction**
SAM3D can take a minute or more to produce a single mesh. Since it runs synchronously in the main loop, the entire controller will stall while it predicts. Only trigger SAM3D online if you specifically need a mesh during the session — otherwise disable it via `enable_sam3d: false` in the config and run it offline on the saved recordings instead.

---

### Playground Scripts

`scripts/playground/` contains development variants:

- **`robot_3d_interactive_control_cv2_test1.py`** — identical to main but with SAM3D disabled. Useful for testing with lower compute load.
- **`test.py`** — legacy single-camera version. Not maintained.
