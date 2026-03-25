# Evaluation

End-to-end evaluation pipelines for static grasping. Two pipelines are provided: one using the D2T (depth-to-touch) model to synthesize tactile images, and one using Tacto-MuJoCo physics simulation to render them.

---

## Quick Start

### D2T static grasping evaluation

```bash
python evaluation/static_grasping/scripts/run_d2t_static_grasping_evaluation.py
```

### Tacto-MuJoCo static grasping evaluation

```bash
python evaluation/static_grasping/scripts/run_tacto_mujoco_static_grasping_evaluation.py
```

---

## Documentation

### Overview

Both pipelines evaluate a closed-loop force controller (Sparsh) on a static grasping task without requiring the robot to be physically grasping an object during evaluation. They differ in how tactile images are produced:

- **D2T pipeline** — captures RGB-D from an Orbbec camera, runs SAM3 segmentation and ICP-based pose tracking, renders contact depth patches from a CAD model, and converts them to synthetic DIGIT images via the UNet D2T model.
- **Tacto-MuJoCo pipeline** — same perception front-end, but inserts the tracked object pose into a MuJoCo scene with Tacto and renders DIGIT images directly from physics simulation. The physical DIGIT sensor interface is replaced by `MockDigitSensor`, allowing the full Sparsh stack to run unmodified.

Both pipelines feed their synthetic tactile images into the Sparsh force controller and log the resulting force estimates.

---

### Directory Structure

```
evaluation/
└── static_grasping/
    └── scripts/
        ├── run_d2t_static_grasping_evaluation.py           # 6-stage D2T pipeline
        ├── run_tacto_mujoco_static_grasping_evaluation.py  # Tacto-MuJoCo pipeline
        └── mock_digit_sensor.py                            # MockDigitSensor — Tacto-backed Digit drop-in
```

---

### D2T Pipeline Stages

| Stage | Description |
|-------|-------------|
| 1 | RGB+Depth capture from Orbbec camera with SAM3 segmentation |
| 2 | CAD model reconstruction and pose estimation |
| 3 | ICP-based pose tracking |
| 4 | Contact depth patch rendering from CAD model and tracked pose |
| 5 | D2T UNet: depth patch → synthetic DIGIT tactile image |
| 6 | Force control loop using predicted DIGIT signals |

---

### `MockDigitSensor` (`scripts/mock_digit_sensor.py`)

Drop-in replacement for `digit_interface.Digit` that serves Tacto-rendered images instead of reading from USB hardware. Implements the full Digit API subset used by the Sparsh pipeline.

```python
from evaluation.static_grasping.scripts.mock_digit_sensor import MockDigitSensor

mock = MockDigitSensor("MOCK_LEFT", width=320, height=240)
mock.update_frame(tacto_bgr_image)   # push a new Tacto render each iteration
frame = mock.get_frame_safe()        # Sparsh reads it here
```

---

### Requirements

**Python packages:**
```
torch
opencv-python
numpy
open3d
omegaconf
mujoco
tacto
sam3
```
