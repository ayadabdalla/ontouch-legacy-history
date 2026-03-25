# SAM

Segmentation wrappers and inference scripts built on [SAM 2](https://github.com/facebookresearch/sam2) and [SAM3](https://github.com/facebookresearch/sam2) (SAM 2 with text prompts). Supports streaming online segmentation, offline batch inference, 3D mesh extraction via SAM3D, and dataset preparation utilities.

---

## Quick Start

### Run SAM2 online segmentation

```python
from sam.src.sam2_class import SAM2Segmentator

seg = SAM2Segmentator(
    model_cfg="sam2_hiera_large.yaml",
    checkpoint_path="/path/to/sam2.pt"
)

for frame_bgr in camera_stream:
    mask, overlay = seg.segment(frame_bgr)
```

### Run SAM3 with a text prompt

```python
from sam.src.sam3_class import SAM3Segmentator

seg = SAM3Segmentator(text_prompt="strawberry")

for frame_bgr in camera_stream:
    mask = seg.segment(frame_bgr)
```

### Run offline SAM3 inference on a recorded dataset

```bash
python sam/scripts/run_sam3_offline.py
```

---

## Documentation

### Directory Structure

```
sam/
├── src/
│   ├── sam2_class.py                          # SAM2Segmentator — streaming SAM2 wrapper
│   ├── sam3_class.py                          # SAM3Segmentator — streaming SAM3 with text prompts
│   └── sam3d_class.py                         # SAM3DReconstructor — 3D mesh from SAM3 output
├── sam3d/
│   ├── readme.md                              # SAM3D extraction workflow notes
│   ├── sam3d_inference.py                     # SAM3D inference entry point
│   ├── offline_inference_sam3D_full_output.py # Full SAM3D output extraction
│   ├── offline_inference_sam3D_clearest_view.py # Extract clearest-view mesh per object
│   ├── extract_pose_and_mesh_from_sam3d_output.py
│   ├── fix_empty_masks.py
│   └── batch_extract_and_copy_sam3d.py        # Batch extract + copy clearest-view meshes
└── scripts/
    ├── run_sam2_offline.py    # Offline SAM2 segmentation on recorded frames
    └── run_sam3_offline.py    # Offline SAM3 segmentation on recorded frames
```

---

### Requirements

**Python packages:**
```
torch
opencv-python
numpy
sam2           # facebookresearch/sam2
sam3           # SAM 2 with text-prompt support
```

**Hardware:**
- CUDA GPU strongly recommended for real-time performance.

---

### `SAM2Segmentator` (`src/sam2_class.py`)

Streaming SAM2 wrapper with centroid tracking and light-blue mask overlay.

```python
SAM2Segmentator(model_cfg="sam2_hiera_large.yaml", checkpoint_path=None)
```

Initializes a `sam2_camera_predictor` for online, frame-by-frame segmentation.

---

### `SAM3Segmentator` (`src/sam3_class.py`)

Streaming SAM3 wrapper with text prompt support. SAM3 requires a directory of frames internally; the wrapper manages a temporary directory updated incrementally for streaming use.

```python
SAM3Segmentator(text_prompt="object")
```

---

### `SAM3DReconstructor` (`src/sam3d_class.py`)

Extracts 3D meshes from SAM3 output `.npz` files (point maps + masks). Used in the static grasping evaluation pipeline for object pose estimation.

---

### SAM3D Workflow (`sam3d/readme.md`)

1. Run `extract_sam3D.py` (Orbbec) or `check_formask.py` (generic) to produce SAM3D input.
2. Run `sam3D_file_extraction.py` to extract per-frame keys from the `.npz` output under `sam3D_output/`.
3. Use `cropped_pointmap` to get color from the point map via depth thresholding.
