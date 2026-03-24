# Sparsh

Integration layer between live Digit sensor streams and [Sparsh](https://github.com/facebookresearch/sparsh) — Meta's self-supervised tactile model for force and contact estimation. Handles sensor connection, background subtraction, rolling frame buffering, and model input construction.

---

## Quick Start

```bash
python sparsh/scripts/digit_force_estimation.py
```

Connects to the robot and two Digit sensors, loads the latest Sparsh checkpoint, and runs force estimation in a loop. Configure via `sparsh/config/force_estimation.yaml`.

---

## Documentation

### Overview

Sparsh takes background-subtracted tactile images (optionally multiple frames concatenated for temporal context) and estimates contact force. This module wraps the sensor-side data preparation: it connects to the Digit hardware, captures a free-touch background frame at startup, maintains a rolling buffer of recent frames, and serves pre-processed inputs ready for Sparsh inference on each call.

---

### Directory Structure

```
sparsh/
├── src/
│   └── digit_force_estimation_inputs.py   # DemoForceFieldData — sensor I/O and input prep
└── scripts/
    └── digit_force_estimation.py          # Demo inference script with robot and force controller
```

---

### Requirements

**Python packages:**
```
torch
torchvision
opencv-python
numpy
omegaconf
hydra-core
digit-interface
```

---

### `DemoForceFieldData`

Manages sensor connection and produces model-ready inputs.

```python
from omegaconf import OmegaConf
from sparsh.src.digit_force_estimation_inputs import DemoForceFieldData

config = OmegaConf.create({
    "sensor": "digit",           # "digit" or "gelsight_mini"
    "out_format": "concat_ch_img",
    "frame_stride": 5,           # spacing between frames in the temporal window
    "num_frames": 2,             # number of frames to concatenate
    "transforms": {"resize": (224, 224)}
})

demo = DemoForceFieldData(config, digit_serial="D20866")

while True:
    inputs = demo.get_model_inputs()
    # inputs["image"]               — concatenated background-subtracted frames, tensor [num_frames*3, H, W]
    # inputs["image_bg"]            — first frame + background pair, tensor [6, H, W]
    # inputs["current_image_color"] — latest raw frame, numpy (H, W, 3)
```

At construction the sensor is warmed up over 100 frames and the first stable frame is stored as the background reference.

#### Input preparation

Each frame is background-subtracted using `compute_diff`: signed pixel difference normalized to `[0, 1]` with a 0.5 offset, then resized to the configured resolution. `num_frames` frames are sampled from the rolling buffer at intervals of `frame_stride` and concatenated channel-wise to provide temporal context.

---

### Inference script (`scripts/digit_force_estimation.py`)

Loads the Sparsh model checkpoint via Hydra from `sparsh/config/force_estimation.yaml`, connects to the robot via RPC, initializes both Digit sensors, and constructs a force controller with the following PD parameters:

| Parameter | Value | Description |
|-----------|-------|-------------|
| `kp_slow` | 0.0025 | Slow proportional gain |
| `kp_fast` | 4.0 | Fast proportional gain |
| `kd` | 0.001 | Derivative gain |
| `target_normal_max` | ~0.133 m | Target maximum normal displacement |
| `target_shear_mean` | ~0.069 m | Target mean shear displacement |
| `target_shear_max` | ~0.560 m | Target maximum shear displacement |

The model runs in a background process (non-blocking) via `multiprocessing.Process` so the main loop can continue handling sensor data.
