# Camera

Python wrappers for RGB-D camera hardware. Provides a unified interface for Intel RealSense and Orbbec cameras, with streaming scripts for live preview and data saving.

Tested with: **Intel RealSense D405**, **Intel RealSense D435**, **Orbbec Femto Bolt**.

---

## Quick Start

### Stream and preview a RealSense camera

```bash
python camera/scripts/stream_realsense_rgbd.py
```

### Stream and preview an Orbbec camera

```bash
python camera/scripts/stream_orbbec_rgbd.py
```

### Use a camera in your own script

```python
from camera.realsense_camera import RealSenseCamera

cam = RealSenseCamera()
cam.initialize_stream(serial_number="244222071045")
color, depth, depth_scale = cam.get_aligned_rgbd()
cam.stop_stream()
```

```python
from camera.orbbec_camera import OrbbecCamera

cam = OrbbecCamera()
cam.initialize_stream()
color, depth, depth_scale = cam.get_aligned_rgbd()
cam.stop_stream()
```

---

## Documentation

### Overview

The module is built around a common base class (`CameraInterface`) that both hardware implementations extend. This means any code that uses `get_aligned_rgbd()` or `get_intrinsics()` works the same way regardless of which camera is connected.

---

### Directory Structure

```
camera/
├── camera.py              # Abstract base class and CameraIntrinsics data class
├── realsense_camera.py    # Intel RealSense implementation
├── orbbec_camera.py       # Orbbec implementation
└── scripts/
    ├── stream_realsense_rgbd.py   # Multi-camera RealSense viewer with save
    ├── stream_orbbec_rgbd.py      # Orbbec RGB-D viewer
    └── stream_orbbec.py           # Basic Orbbec colour viewer
```

---

### Requirements

**Python packages:**
```
pyrealsense2       # for RealSense cameras
pyorbbecsdk        # for Orbbec cameras
opencv-python
numpy
omegaconf
```

---

### Base Interface (`camera.py`)

All camera classes implement:

| Method | Description |
|--------|-------------|
| `initialize_stream(serial_number, cfg, expose)` | Start the camera pipeline |
| `get_image_from_stream(frame_index)` | Get a single colour frame as a BGR numpy array |
| `get_aligned_rgbd()` | Get a colour/depth pair with depth aligned to the colour frame |
| `get_intrinsics()` | Return camera intrinsic parameters |
| `stop_stream()` | Shut down the pipeline |

`get_aligned_rgbd()` returns `(color, depth, depth_scale)`:
- `color` — numpy array (H, W, 3)
- `depth` — numpy array (H, W), uint16 raw depth values
- `depth_scale` — scale factor to convert depth values to metres

`CameraIntrinsics` stores `fx`, `fy`, `cx` (`ppx`), `cy` (`ppy`), and distortion coefficients `k1`, `k2`, `k3`, `p1`, `p2`. Values can be accessed by key (`intrinsics["fx"]`).

---

### RealSense Camera (`realsense_camera.py`)

Intrinsics are queried live from the hardware. If multiple RealSense cameras are connected, pass the serial number to select the right one:

```python
cam.initialize_stream(serial_number="244222071045")
```

**Exposure control** — pass `expose=True` to disable auto-exposure and apply manual exposure settings:

```python
cam.initialize_stream(serial_number="...", expose=True)
```

Stream resolution and framerate are read from the `cfg` object if provided:

```python
from omegaconf import OmegaConf
cfg = OmegaConf.load("calibration/conf/kalibr.yaml")
cam.initialize_stream(serial_number="...", cfg=cfg)
```

---

### Orbbec Camera (`orbbec_camera.py`)

Intrinsics are currently hardcoded for the Orbbec Femto Bolt — update them in `get_intrinsics()` if using a different model.

Hardware frame synchronisation is enabled by default and aligns the depth frame to the colour frame before returning.

Depth values outside the range 20 mm – 10 000 mm are set to zero.

---

### Streaming Scripts

#### `scripts/stream_realsense_rgbd.py`

Streams aligned RGB-D from one or more RealSense cameras simultaneously. Camera names and serial numbers are configured at the top of the script:

```python
cameras_info = {
    "D435_1": "244222071045",
    "D405":   "218622278131"
}
```

After each frame, the script prompts whether to save. Saved files:
- `<camera_name>_color.png`
- `<camera_name>_depth.npy`
- `<camera_name>_depth_scale.txt`

Press **Ctrl+C** to stop all cameras cleanly.

---

#### `scripts/stream_orbbec_rgbd.py`

Streams aligned RGB-D from an Orbbec camera. Displays colour and normalised depth side by side. Pass `--enable_sync false` to disable hardware frame synchronisation:

```bash
python camera/scripts/stream_orbbec_rgbd.py --enable_sync false
```

Press **ESC** or **Ctrl+C** to stop.

---

#### `scripts/stream_orbbec.py`

Minimal interactive colour-only viewer for Orbbec cameras.

| Key | Action |
|-----|--------|
| `v` | Start continuous video stream |
| `s` | Save current frame as `color_image.png` |
| `q` | Quit |
