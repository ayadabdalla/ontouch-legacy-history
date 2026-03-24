# Datasets

PyTorch dataset and preprocessing scripts for the OnTouch data format. Pairs rendered depth patches with background-subtracted Digit tactile images, filtered to contact frames only.

---

## Quick Start

### Use the dataset in training

```python
from datasets.ontouch_dataset import DepthToTouchDataset

ds = DepthToTouchDataset(
    base_directory_address="/path/to/recordings/",
    contact_max_m=0.04,
    side="both",
    require_both_contact=True,
    rotate_180=True,
    use_colormap=False,     # True = 3ch Turbo depth, False = 1ch grayscale
    resize_to=(256, 256),
)

x, y, meta = ds[0]
# x: [1 or 3, H, W] depth tensor
# y: [3, H, W] background-subtracted Digit RGB tensor
```

Multiple recording roots can be passed as a list — they are merged into a single dataset:

```python
ds = DepthToTouchDataset(base_directory_address=["/path/a/", "/path/b/"])
```

### Preprocess raw recordings

```bash
# Extract .npz collections to per-frame files
python datasets/data_preprocessing/scripts/extract_dataset.py

# Store the clearest-view frame per camera per recording (used as input to SAM3D for mesh prediction)
python datasets/data_preprocessing/scripts/retrieve_closest_frame_with_highest_n_per_camera.py
```

---

## Documentation

### Overview

Raw recordings are stored as `.npz` files, one per collection session. The preprocessing scripts extract these into a structured folder layout that `DepthToTouchDataset` can read. The dataset then loads depth patches and Digit frames, aligns them via a manifest, filters to contact frames, and subtracts a free (no-contact) background frame from the Digit image to isolate the deformation signal.

---

### Directory Structure

```
datasets/
├── ontouch_dataset.py                    # DepthToTouchDataset and I/O helpers
└── data_preprocessing/
    └── scripts/
        ├── extract_dataset.py                                           # Unpack .npz collections to disk
        ├── extract_segmentation_mask_images.py                          # Export mask PNGs
        ├── extract_segmentation_mask_images_with_collection_duplicates_fix.py  # Fix duplicate masks, then export
        └── retrieve_closest_frame_with_highest_n_per_camera.py         # Best-frame selector per camera
```

---

### Requirements

**Python packages:**
```
torch
torchvision
opencv-python
numpy
Pillow
imageio
omegaconf
```

---

### Data Layout

`get_data_paths_from_inController_collection` discovers recording folders by walking a root directory and finding `.npz` files that have a corresponding `extracted_<name>/` folder alongside them. The expected folder structure after extraction:

```
<recording_root>/
└── <session_name>/
    ├── <session_name>.npz                 # Raw collection archive
    └── extracted_<session_name>/
        ├── cam_renders/                   # Rendered depth patches (16-bit PNG, millimetres)
        │   ├── <frame>_cam_left_*_depth.png
        │   ├── <frame>_cam_right_*_depth.png
        │   └── manifest.npz              # Per-frame metadata (recording_frame_idx, fitness, icp_rmse, ...)
        ├── digit1_frames/                 # Digit RIGHT RGB frames (PNG, indexed by recording frame)
        └── digit2_frames/                 # Digit LEFT RGB frames (PNG, indexed by recording frame)
```

`digit1` and `digit2` are numbered by the order their serial numbers appear in the collection config. In the default config, `digit1` = right and `digit2` = left — where right/left is from the robot's own perspective.

---

### Index Alignment

Depth patches are numbered sequentially (`frame_idx` 0..M-1) but some robot-trajectory frames are skipped if ICP pose estimation fails. Digit frames are stored by their original recording-frame number. `manifest['recording_frame_idx'][i]` maps depth patch `i` to the correct Digit frame index. The dataset uses this to avoid misaligned pairs.

---

### `DepthToTouchDataset`

#### Constructor parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `base_directory_address` | — | Path or list of paths to recording roots |
| `contact_max_m` | `0.04` | Frames with median valid depth ≤ this (metres) are kept as contact |
| `far_clip_m` | `10.0` | Depth values ≥ this are treated as invalid (set to NaN) |
| `side` | `"both"` | `"left"`, `"right"`, or `"both"` — which Digit sensor(s) to include |
| `require_both_contact` | `True` | If True, only keeps frames where **both** sides are in contact (intersection); if False, uses union |
| `subtract_background` | `True` | Subtract the free-touch reference frame from the Digit image |
| `bg_frame` | `3` | 1-based index of the frame used as the free-touch background reference |
| `rotate_180` | `True` | Rotate depth patches 180° (corrects sensor mounting orientation) |
| `use_colormap` | `False` | If True, maps depth to 3ch Turbo RGB; if False, returns 1ch grayscale |
| `resize_to` | `None` | `(W, H)` to resize both depth and Digit images |

#### Sample format

Each `ds[i]` returns `(x, y, meta)`:

| Field | Shape | Description |
|-------|-------|-------------|
| `x` | `[1 or 3, H, W]` | Normalized depth in `[0,1]` — 1ch grayscale or 3ch Turbo |
| `y` | `[3, H, W]` | Background-subtracted Digit RGB in `[0,1]` |
| `meta` | `dict` | Side, frame indices, depth normalization range, file paths, ICP fitness/RMSE |

#### Contact filtering

A frame is classified as contact if `median(valid_depth_pixels) <= contact_max_m`. This is computed once at dataset initialization by scanning all depth files. With `require_both_contact=True` (default), only frames where both the left and right Digit are simultaneously in contact are included.

#### Background subtraction

The Nth frame (default: frame 3) is loaded from each Digit stream as the free-touch reference — a frame captured before any object contact. The dataset subtracts it from each contact frame as an absolute difference, then normalizes by the maximum pixel value. This removes sensor baseline variation and lighting, leaving only the deformation caused by contact.

---

### Preprocessing Scripts

#### `extract_dataset.py`

Unpacks raw `.npz` collection archives to structured per-frame folders. Each key in the archive is written to its own subdirectory under `extracted_<name>/`:
- Image arrays (detected by key name or shape) → individual PNGs
- Numeric arrays (poses, joint angles, gripper widths, timestamps) → `.npy` files
- Scalar/text data → `.txt` files

Configure via `conf/data_extraction.yaml`. Only archives that do not yet have an `extracted_` folder are processed.

#### `extract_segmentation_mask_images.py`

Reads `segmentation_masks/segmentation_masks.npy` (array of per-timestep dicts, one mask per camera) and writes one 8-bit binary PNG per (frame, camera) pair to `segmentation_masks_output/`.


#### `retrieve_closest_frame_with_highest_n_per_camera.py`

Selects the single clearest-view frame per camera per recording to feed into SAM3D for mesh prediction. For each camera (`orbbec`, `rs_D405`, `rs_D435`) it scores every frame by:

```
score(t) = n_valid_mask_pixels(t) × mean_depth_metres(t)²
```

Raw mask pixel count scales with 1/d² under perspective projection, so a close frame wins trivially even with poor coverage. Multiplying by mean depth² corrects for this, making the score approximate solid-angle coverage independent of distance. Among frames within 10% of the top score, ties are broken by preferring the closest perspective (highest raw pixel count).

Outputs per recording to `best_frame_per_camera/`:
- `{cam}_color.png`, `{cam}_depth.npy`, `{cam}_mask.png`
- `best_frames.json` — frame index and scores per camera
