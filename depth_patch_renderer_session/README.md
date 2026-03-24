# Depth Patch Renderer Session

Real-to-sim pipeline that replays real robot recordings in MuJoCo to generate synthetic RGB-D images of contact patches as seen from the Digit sensor fingertip cameras. Given real arm trajectories and per-frame object poses from the ICP tracker, it recreates each scene in simulation and renders depth patches from both Digit camera viewpoints. The rendered depth patches are the inputs to the D2T model.

---

## Quick Start

```bash
python depth_patch_renderer_session/scripts/gen_touched_depth_patch_real_to_sim.py
```

Configure via `config/gen_touched_depth_patch_real_to_sim.yaml` before running. Key fields:

```yaml
Objects_parent_path: /path/to/recordings/
EXTRACTED_DIR_PREFIX: extracted_
OUTPUT_DIR_NAME: cam_renders

MJ_XML: /path/to/scene.xml
OBJECT_BODY_NAME: strawberry         # substring matched against body/mesh names in XML
MESH_DIR_SUBPATH: sam3d/mesh/        # where to find mesh.obj inside each recording dir
RECON_SUBPATH: offline_pose_tracker
RECON_FILE_PATTERN: "{key}_object_pose.npz"
RECON_KEYS: ["orbbec"]

RENDER_W: 240
RENDER_H: 320
SAVE_EVERY: 1
N_SIM_STEPS: 10
```

Recordings that already have a non-empty `OUTPUT_DIR_NAME` folder are skipped. Set `OVERWRITE: true` to re-render.

---

## Documentation

### Overview

Each recording contains a real robot joint trajectory and object poses estimated by the offline ICP tracker. The renderer loads the object's mesh (scaled to match what ICP used), patches it into the MuJoCo scene XML, then replays the trajectory frame by frame — setting robot joint angles, gripper width, and object pose — and renders RGB and depth from `cam_left_digit` and `cam_right_digit`. Output depth images are in millimetres (uint16 PNG) and are what `DepthToTouchDataset` loads as the model input `x`.

A `manifest.npz` is written alongside the renders to track which recording frame each depth patch came from — this is what `DepthToTouchDataset` uses to align depth patches with the correct Digit captures.

---

### Directory Structure

```
depth_patch_renderer_session/
├── scripts/
│   └── gen_touched_depth_patch_real_to_sim.py   # Main rendering script
└── depth_patch_utils/
    ├── depth_patch_renderer.py           # DepthPatchRenderer class
    ├── camera_3d_pose_renderer_utils.py  # Pose loading and selection
    ├── robot_renderer_utils.py           # Joint mapping and trajectory helpers
    ├── gripper_renderer_utils.py         # Gripper width loading and conversion
    ├── object_renderer_utils.py          # Mesh patching and body discovery
    ├── math_renderer_utils.py            # deg→rad detection, rotation matrix → quaternion
    └── file_readers_utils.py             # Path helpers
```

---

### Requirements

**Python packages:**
```
mujoco
numpy
imageio
omegaconf
open3d        # for mesh scaling
```

**Hardware/data:**
- MuJoCo scene XML with FR3 arm joints, gripper actuator, object body, and `cam_left_digit` / `cam_right_digit` cameras
- Per-recording `mesh.obj` (from SAM3D) and ICP pose NPZ (from offline ICP tracker)

---

### `DepthPatchRenderer`

```python
from depth_patch_renderer_session.depth_patch_utils import DepthPatchRenderer

renderer = DepthPatchRenderer(
    scene_xml_path="scene.xml",
    render_width=240,
    render_height=320,
    object_mesh_path="mesh.obj",
    object_body_name="strawberry",
)

output = renderer.render_frame(
    object_pose=(position, quaternion),   # (3,) and (4,) wxyz
    robot_qpos=joint_positions,           # (7,) radians
    gripper_width=0.05,                   # metres
)

depth_mm = output.depth_mm["cam_left_digit"]   # (H, W) uint16
rgb      = output.rgb["cam_right_digit"]        # (H, W, 3) uint8
```

Can also be used as a context manager (`with DepthPatchRenderer(...) as r:`).

The object mesh is patched into the scene XML at construction time via a temporary file — no manual XML edits required.

#### `RenderOutput`

| Field | Type | Description |
|-------|------|-------------|
| `rgb` | `dict[str, ndarray]` | `(H, W, 3)` uint8 RGB per camera |
| `depth` | `dict[str, ndarray]` | `(H, W)` float32 depth in metres per camera |
| `depth_mm` | `dict[str, ndarray]` | `(H, W)` uint16 depth in millimetres per camera |

---

### Pose Sources and Scale Matching

Object pose resolution priority (per frame):
1. `T_robot_from_cad` from the ICP NPZ — already in robot/world frame, used directly
2. `camera_to_world @ T_camera_from_cad` — if `CAM_TO_ROBOT_PATH` is set in config
3. `T_camera_from_cad` — last-resort fallback (assumes camera == world frame)

The ICP tracker applies a uniform `mesh_scale_scalar` and a `pca_scale_matrix` (3×3) to the CAD mesh during tracking. The renderer reads these from the ICP NPZ and applies the same combined transform to the source OBJ before loading it into MuJoCo, so the rendered geometry is consistent with the tracked poses.

When multiple RECON_KEYS are present, `best_pose_by_rmse()` selects the pose with the lowest ICP RMSE among candidates with fitness ≥ `MIN_ICP_FITNESS`. Ties are broken by highest fitness.

---

### Outputs

Per recording, written to `{recording_dir}/{OUTPUT_DIR_NAME}/`:

| File | Description |
|------|-------------|
| `cam_left_digit_{idx:06d}.png` | RGB render from left Digit camera |
| `cam_left_digit_{idx:06d}_depth.png` | uint16 depth in mm from left camera |
| `cam_right_digit_{idx:06d}.png` | RGB render from right Digit camera |
| `cam_right_digit_{idx:06d}_depth.png` | uint16 depth in mm from right camera |
| `manifest.npz` | Per-frame index (see below) |

#### `manifest.npz` arrays (all aligned, length N)

| Key | dtype | Description |
|-----|-------|-------------|
| `frame_idx` | int32 | Sequential counter of saved depth patches (0..N-1) |
| `recording_frame_idx` | int32 | Original recording frame number — use this to look up the matching Digit capture |
| `timestamp_s` | float64 | Per-frame timestamp in seconds |
| `pose_source` | str | Which RECON_KEY supplied the chosen pose |
| `fitness` | float32 | ICP fitness (NaN when unavailable) |
| `icp_rmse` | float32 | ICP RMSE (NaN when unavailable) |
| `pose_success` | bool | Whether the tracker reported success |
| `rgb_{cam}` | object | Absolute paths to RGB images per camera |
| `depth_{cam}` | object | Absolute paths to depth images per camera |

---

### Utility Modules

| Module | Contents |
|--------|----------|
| `robot_renderer_utils.py` | `choose_arm_mapping` — auto-detects FR3 joint names (`fr3_joint1..7`, `panda_joint*`, etc.) with fallback to first 7 hinge joints; `ensure_Tx7` — reshape/validate joint trajectory array |
| `gripper_renderer_utils.py` | `load_gripper_width_series` — loads from `.npy`, multiple `.npy` files, or `.csv`; `width_to_ctrl` — converts metres/normalized/raw to actuator control range |
| `object_renderer_utils.py` | `patch_object_mesh_in_xml` — replaces the target body's mesh file in the XML; `find_object_body` — locates the body by name and returns its control mode (mocap or free joint) |
| `camera_3d_pose_renderer_utils.py` | `load_offline_tracker_poses` — loads ICP NPZ into a dense per-frame timeline; `best_pose_by_rmse` — selects best pose across camera keys; `load_sam3d_poses` — loads SAM3D pose dict format |
| `math_renderer_utils.py` | `maybe_deg2rad` — detects and converts degrees to radians; `rmat_to_quat_wxyz` — rotation matrix to quaternion |
| `file_readers_utils.py` | `recording_root_from_traj` — extracts recording root dir from a trajectory file path |
