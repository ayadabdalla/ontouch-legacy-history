# RoMa Session

UI-friendly wrapper around [RoMa](https://parskatt.github.io/RoMa/) — a robust dense feature matcher. Handles lazy model loading, image pair management, interactive and programmatic query injection, correspondence sampling, and overlay rendering.

---

## Quick Start

### Interactive usage (click to select points)

```python
from RoMa_session.RoMa_session import RoMaSession

session = RoMaSession()
session.ensure_loaded()

session.set_image_a(frame_a_bgr)
session.set_image_b(frame_b_bgr)

# Opens OpenCV click UI on image A; user clicks query points
session.launch_click_ui_and_match()

overlay = session.draw_overlays()   # side-by-side with match lines
```

### Programmatic usage

```python
session = RoMaSession()
session.ensure_loaded()
session.set_image_a(frame_a_bgr)
session.set_image_b(frame_b_bgr)
session.set_queries([(x1, y1), (x2, y2)])
session.match()

# correspondences in B
pts_b = session.matched_pts_b    # numpy (N, 2) pixel coords
```

---

## Documentation

### Overview

`RoMaSession` wraps a RoMa outdoor model behind a minimal stateful API. Images are set as a pair (A and B); query points in A are matched to B in one forward pass. This is a **pairwise** matcher — not streaming. Re-run `match()` whenever the image pair or queries change.

The model loads lazily on the first call to `ensure_loaded()`.

---

### Directory Structure

```
RoMa_session/
├── RoMa_session.py    # RoMaSession class + coordinate helpers
└── roma_utils.py      # Open3D geometry rendering utility
```

---

### Requirements

**Python packages:**
```
torch
opencv-python
numpy
open3d
romatch          # parskatt/RoMa
```

**Hardware:**
- GPU recommended. Falls back to CPU/MPS automatically.

---

### `RoMaSession`

```python
RoMaSession(
    device=None,          # "cuda" / "mps" / "cpu"; auto-detected if None
    output_resolution=None,
)
```

---

### Key Methods

| Method | Description |
|--------|-------------|
| `ensure_loaded()` | Lazy-load the RoMa outdoor model. Safe to call multiple times. |
| `set_image_a(bgr)` | Set the reference image (query side). |
| `set_image_b(bgr)` | Set the target image (match side). |
| `set_queries(pts)` | Set query points as a list of `(x, y)` pixel tuples. |
| `match()` | Run matching; populates `matched_pts_b`. |
| `launch_click_ui_and_match()` | Open OpenCV click UI on image A, then run matching. |
| `draw_overlays()` | Return a side-by-side BGR visualization with match lines. |

---

### Coordinate Helpers

| Function | Description |
|----------|-------------|
| `px_to_norm(kpts_px, H, W)` | Convert pixel coords to normalized `[-1, 1]` |
| `norm_to_px(kpts_norm, H, W)` | Convert normalized `[-1, 1]` coords back to pixels |

---

### Utilities (`roma_utils.py`)

#### `render_geometry_from_camera`

```python
render_geometry_from_camera(geom, K, width, height, T_cam_world, background=(1,1,1,1))
```

Renders an Open3D geometry object to color and depth images from a pinhole camera defined by intrinsics `K` and extrinsics `T_cam_world`. Returns `(color_bgr, depth_float32)`.
