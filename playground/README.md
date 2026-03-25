# Playground

Standalone scripts for exploratory 3D reconstruction, point cloud registration, RealSense camera utilities, and image processing experiments. Not part of the main pipeline — use these for quick experiments and prototyping.

---

## Documentation

### Directory Structure

```
playground/
├── point_cloud_registration.py                      # ICP / point cloud alignment experiments
├── rcs_3d_play.py                                   # Interactive 3D visualization with rcsss cameras
├── rcs_reconstruct_3d_from_rscameras_legacy.py      # Legacy 3D reconstruction from RealSense cameras
├── resize_and_save_image.py                         # Batch image resize utility
├── rs_json_analyzer.py                              # Parse and analyze RealSense JSON config files
└── threed_recon_multiple_cameras.py                 # Multi-camera 3D reconstruction prototype
```

---

### Scripts

| Script | Description |
|--------|-------------|
| `point_cloud_registration.py` | Experiments with Open3D ICP-based point cloud alignment. |
| `rcs_3d_play.py` | Interactive 3D scene visualization driven by rcsss-connected cameras. |
| `rcs_reconstruct_3d_from_rscameras_legacy.py` | Earlier multi-RealSense 3D reconstruction approach, kept for reference. |
| `resize_and_save_image.py` | Load images from a directory, resize to a target resolution, and save. |
| `rs_json_analyzer.py` | Load and inspect RealSense device configuration JSON files. |
| `threed_recon_multiple_cameras.py` | Prototype for fusing depth from multiple calibrated cameras into a single point cloud. |

---

### Requirements

**Python packages:**
```
open3d
opencv-python
numpy
pyrealsense2    # Intel RealSense SDK
```
