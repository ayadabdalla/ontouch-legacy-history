# CoTracker Session

Stateful wrapper around [CoTracker3's](https://github.com/facebookresearch/co-tracker) online predictor. Handles model loading, frame ingestion, online inference, and trajectory visualisation. Supports both interactive point selection via an OpenCV UI and fully programmatic query injection.

---

## Quick Start

### Interactive usage (click to select points)

```python
from cotracker_session.cotracker_session import CoTrackerSession

session = CoTrackerSession()          # auto-selects CUDA / MPS / CPU
session.ensure_loaded()

# Show a click UI on the first frame — user clicks points, presses ENTER
if session.launch_click_ui_and_set_queries(first_frame_rgb):
    session.start(bound_camera=None, seed_frame_rgb=first_frame_rgb)

    for frame in subsequent_frames:
        session.ingest_frame(frame)
        overlay = session.draw_overlays(frame)
        # display / save `overlay`
```

### Programmatic usage (no UI)

```python
session = CoTrackerSession(checkpoint="/path/to/cotracker3.pth")
session.ensure_loaded()
session.set_queries([(320, 240), (100, 150)])   # (x, y) pixel coordinates
session.start(bound_camera=None, seed_frame_rgb=first_frame_rgb)

for frame in subsequent_frames:
    session.ingest_frame(frame)
    overlay = session.draw_overlays(frame)
```

---

## Documentation

### Overview

`CoTrackerSession` wraps CoTracker's stateful online mode behind a minimal API. Frames are pushed in one at a time via `ingest_frame()`; the session accumulates them internally and fires an inference step automatically once a full sliding window is available. Results (tracks and visibility scores) are stored on the object and can be rendered as overlays at any time.

The model is loaded lazily on the first call to `ensure_loaded()` — startup cost is paid once.

---

### Directory Structure

```
cotracker_session/
└── cotracker_session.py    # CoTrackerSession class
```

---

### Requirements

**Python packages:**
```
torch
opencv-python
numpy
cotracker          # facebookresearch/co-tracker
```

**Hardware:**
- GPU recommended (CUDA or Apple MPS). Falls back to CPU automatically.

---

### `CoTrackerSession`

```python
CoTrackerSession(
    checkpoint=None,   # path to .pth file; if None, loads via torch.hub
    device=None,       # "cuda" / "mps" / "cpu"; auto-detected if None
    step=2,            # sliding window step size
)
```

---

### Lifecycle

| Method | Description |
|--------|-------------|
| `ensure_loaded()` | Lazy-load the model. Safe to call multiple times. |
| `start(bound_camera, seed_frame_rgb)` | Reset state, optionally seed with one frame, and activate inference. |
| `pause()` | Suspend inference without clearing state. |
| `resume()` | Resume a paused session. |
| `reset()` | Clear all state (tracks, window, queries, active flag). |

---

### Setting Query Points

Query points define which pixels to track. They must be set before the first inference step fires.

#### Via UI

```python
started = session.launch_click_ui_and_set_queries(first_frame_rgb)
```

Opens an OpenCV window on `first_frame_rgb`. The user clicks points, then:

| Key | Action |
|-----|--------|
| Left click | Add a point |
| `BACKSPACE` | Undo last point |
| `ENTER` | Confirm and close |
| `ESC` | Cancel (resets session) |

Returns `True` if at least one point was confirmed, `False` otherwise.

#### Programmatically

```python
session.set_queries([(x1, y1), (x2, y2), ...], t=0)
```

`t` is the frame index within the current chunk at which the points are initialised (usually `0`).

---

### Frame Ingestion

```python
session.ingest_frame(rgb_frame)   # numpy (H, W, 3) uint8, RGB
```

Appends the frame to the internal window. When the window reaches `2 × step` frames and `session.active` is `True`, an inference step is triggered automatically. Frames are accumulated indefinitely — only the most recent `2 × step` frames are used per step.

---

### Inference

Steps fire inside `ingest_frame()` automatically. Results are stored as:

| Attribute | Shape | Description |
|-----------|-------|-------------|
| `pred_tracks` | `(1, T, N, 2)` | (x, y) pixel coordinates per frame per point |
| `pred_visibility` | `(1, T, N)` | Visibility score (>0 = visible) |

---

### Drawing Overlays

```python
overlay_rgb = session.draw_overlays(image_rgb)
```

Renders onto a copy of `image_rgb` (RGB uint8):
- **Tails** — last 20 positions per tracked point, drawn as polylines in yellow-orange.
- **Current positions** — filled green circle for each visible point.

Points outside the frame bounds or with zero visibility are skipped.

---

### Properties

| Property | Type | Description |
|----------|------|-------------|
| `is_active` | `bool` | Whether inference is running |
| `has_model` | `bool` | Whether the model has been loaded |
