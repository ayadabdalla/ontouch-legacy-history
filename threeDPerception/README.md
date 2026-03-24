# threeDPerception

3D perception tools for object pose tracking and reconstruction. Supports both **online** tracking (real-time ICP during robot interaction) and **offline** batch processing (replaying recordings to produce per-frame object poses for the depth patch renderer).

---

## Quick Start

### Offline ICP pose tracking (main data pipeline step)

```bash
python threeDPerception/scripts/offline_icp_pose_tracking.py
```

Configure via `threeDPerception/conf/offline_icp_pose_tracking.yaml`. Processes all recordings under a root directory, aligns each depth frame to the object mesh via ICP, and saves per-frame poses to NPZ files that the depth patch renderer reads.

### Online tracking in your own script

```python
import open3d as o3d
from threeDPerception.OnlineObjectReconstructor import OnlineObjectReconstructor

mesh = o3d.io.read_triangle_mesh("mesh.obj")
reconstructor = OnlineObjectReconstructor(
    intrinsics=intrinsics,          # o3d.camera.PinholeCameraIntrinsic
    cam2robot=cam_to_robot_4x4,
    gt_geom=mesh,
)

pose, metrics = reconstructor.update(color, depth, mask)
# pose: (4, 4) object pose in camera frame
# metrics: {"fitness": ..., "rmse": ..., "success": bool, ...}
```

### Measure a mesh's bounding box

```bash
python threeDPerception/scripts/measure_obj.py /path/to/mesh.obj
```

---

## Documentation

### Overview

The offline script is the primary data generation tool: given recorded RGB-D frames and segmentation masks, it runs ICP frame-by-frame against the object's CAD mesh and saves poses that the depth patch renderer uses to place the object in simulation. The online classes serve live tracking during collection sessions.

---

### Directory Structure

```
threeDPerception/
├── OnlinePoseTracker.py          # ICP tracker base class + SingleObjectPoseTracker
├── OnlineObjectReconstructor.py  # High-level RGB-D → pose update wrapper
├── Onlineo3d_viewer.py           # Live Open3D visualizer for online tracking
├── reference_index_picker.py     # Interactive tool for picking reference indices
├── utils.py                      # depth_color_mask_to_rgbd, twodpixels_to_pcd_indices
└── scripts/
    ├── offline_icp_pose_tracking.py       # Batch offline ICP pose tracking
    ├── static_object_3dreconstruction.py  # Multi-view static object reconstruction
    ├── conical_object_scan.py             # Robot conical scan trajectory for data capture
    └── measure_obj.py                     # OBJ mesh bounding-box measurement
```

---

### Requirements

**Python packages:**
```
open3d
numpy
opencv-python
trimesh
omegaconf
tqdm
```

---

### Offline ICP Pose Tracking (`scripts/offline_icp_pose_tracking.py`)

Iterates over all extracted recordings under a root directory. For each recording × camera pair it:

1. Loads depth frames, color frames, and segmentation masks
2. Back-projects each masked depth frame to a point cloud in camera frame
3. Aligns the point cloud to the object mesh via **colored ICP** with FPFH global registration warm-start and multi-restart
4. Optionally filters outlier frames by RMSE percentile

Output per recording, saved to `<recording_dir>/<output_subdir>/<camera>_object_pose.npz`:

| Key | Shape | Description |
|-----|-------|-------------|
| `T_camera_from_cad` | `(N,4,4)` | Object pose in camera frame per frame |
| `T_robot_from_cad` | `(N,4,4)` | Object pose in robot frame (if extrinsics available) |
| `icp_fitness` | `(N,)` | ICP fitness score |
| `icp_rmse` | `(N,)` | ICP inlier RMSE |
| `frame_idx` | `(N,)` | Original frame indices in the file list |
| `mesh_path` | str | Mesh file used |
| `pca_scale_matrix` | `(3,3)` | PCA-derived scale matrix applied to mesh |
| `mesh_scale_scalar` | float | Uniform scale applied before PCA |

A copy of the config is saved alongside each NPZ as `<npz>.config.yaml`.

Camera metadata (intrinsics, extrinsics, depth scale) is read from `metadata/metadata.npy` inside each recording directory.

---

### Online Pose Tracker (`OnlinePoseTracker.py`)

#### `SingleObjectPoseTracker`

Tracks a single known object against a fixed target geometry.

```python
from threeDPerception.OnlinePoseTracker import SingleObjectPoseTracker
tracker = SingleObjectPoseTracker(target_mesh_or_pcd, voxel_size=0.003, icp_threshold=0.02)
pose, src, tgt, metrics = tracker.update(pcd_robot, raw_corres=None)
```

Registration uses **point-to-plane ICP** by default. If `raw_corres` (Mx2 int array of source→target index pairs) is provided, uses **RANSAC on correspondences** instead, which is useful for seeding from 2D pixel observations.

Quality gate (all must pass):
- `fitness >= 0.65`
- `rmse <= 2.0 × icp_threshold`
- `fitness × min(N_src, N_tgt) >= 200`

Only accepted poses update `current_pose` and `trajectory`. Failed registrations increment a counter but do not change the stored pose.

---

### Online Object Reconstructor (`OnlineObjectReconstructor.py`)

High-level wrapper used during live collection sessions.

```python
reconstructor = OnlineObjectReconstructor(intrinsics, cam2robot, gt_geom=mesh)
pose, metrics = reconstructor.update(color, depth, mask,
                                     object_observation_keypoints=pixels_Nx2)
```

- Converts the masked RGB-D frame to an Open3D `RGBDImage`, back-projects to a point cloud
- If `object_observation_keypoints` is provided (2D pixel observations), lifts them to 3D via `twodpixels_to_pcd_indices` and builds ICP seed correspondences
- Optionally accepts manually-picked target reference indices via `set_reference_indices()` for more stable seeding
- Rate-limited to ~30 FPS by default (`min_update_interval=0.033 s`)
- Optional `ContinuousO3DViewer` for live visualization

---

### Utilities (`utils.py`)

| Function | Description |
|----------|-------------|
| `depth_color_mask_to_rgbd(color, depth, mask)` | Converts masked RGB-D numpy arrays to an Open3D `RGBDImage`. Applies 1-pixel mask erosion to remove noisy borders, 4-pass iterative hole infill for small gaps, and depth truncation |
| `twodpixels_to_pcd_indices(correspondences, depth, mask, intr, cam2robot, pcd_robot)` | Maps 2D pixel coordinates to indices in an existing point cloud via back-projection and KD-tree nearest-neighbour lookup |
| `make_o3d_intrinsics(fx, fy, cx, cy, width, height)` | Constructs an `o3d.camera.PinholeCameraIntrinsic` |

---

### Other Scripts

**`reference_index_picker.py`** — Opens an interactive Open3D window on the target geometry (mesh or point cloud) for manually picking reference point indices with Shift+Click. Returns indices in pick order for use as `raw_corres` seeds in `SingleObjectPoseTracker`.

**`static_object_3dreconstruction.py`** — `StaticObjectReconstructor`: integrates depth frames from multiple robot arm poses into a single aligned point cloud. Uses hand-eye transform and optional ICP refinement between views.

**`conical_object_scan.py`** — Drives the robot arm through a conical trajectory around an object, capturing aligned RGB-D frames at each pose. Used to collect multi-view data for `StaticObjectReconstructor`.

**`measure_obj.py`** — Reads an OBJ file and prints the axis-aligned bounding box dimensions and maximum axis length. Useful for verifying mesh scale before feeding it to ICP.
