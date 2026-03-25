# Visualization

Scripts for visualizing collected datasets, depth-to-touch samples, force controller outputs, and tactile/visual patch comparisons.

---

## Quick Start

### Visualize a collection

```bash
python visualization/scripts/visualize_collection.py
```

### Visualize force controller output

```bash
python visualization/scripts/visualize_force_controller.py
```

---

## Documentation

### Directory Structure

```
visualization/
└── scripts/
    ├── visualize_collection.py                  # Browse and diff images from a collection folder
    ├── visualize_depth_to_touch_dataset.py      # Display depth + tactile pairs from a D2T dataset
    ├── visualize_force_controller.py            # Plot or replay force controller signals
    ├── compare_visual_patches_with_touches.py   # Side-by-side visual patch vs. tactile comparison
    ├── render_alpha_images.py                   # Render RGBA/alpha-composited images
    └── simple_images_visulalizer.py             # Minimal image folder viewer
```

---

### Scripts

| Script | Description |
|--------|-------------|
| `visualize_collection.py` | Load images from a folder, highlight frame differences, and display them in sequence using OpenCV. |
| `visualize_depth_to_touch_dataset.py` | Display depth image and corresponding tactile image pairs from a `DepthToTouchDataset`. |
| `visualize_force_controller.py` | Load and replay logged force controller signals; useful for debugging Sparsh outputs. |
| `compare_visual_patches_with_touches.py` | Show cropped visual patches alongside their matched tactile readings for qualitative inspection. |
| `render_alpha_images.py` | Composite RGBA images over a background for report figures. |
| `simple_images_visulalizer.py` | Minimal folder viewer: loads all images in a directory and steps through them with a keypress. |

---

### Requirements

**Python packages:**
```
opencv-python
numpy
omegaconf
```
