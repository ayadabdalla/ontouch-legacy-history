# D2T — Depth to Touch

Learns the implicit force and contact interactions at a surface by predicting the **background-subtracted Digit tactile image** from a **depth image** of a contact patch. The tactile target is a difference image — raw touch minus a free (no-contact) background — which isolates the deformation signal caused by contact. The supervision is image-based, but what the model learns is the underlying physical relationship between surface geometry and touch. A UNet is trained on paired depth/tactile recordings from the `datasets` module and produces RGB tactile images at inference time.

---

## Quick Start

### Train

```bash
python D2T/scripts/train_unet.py
```

Configure via `D2T/cfg/train_unet.yaml` before running. Key fields:

```yaml
base: /path/to/dataset/          # root of DepthToTouchDataset
outdir: /path/to/outputs/
checkpoint: ~                    # resume from checkpoint (or null)

img_size: [256, 256]
use_colormap: false              # true = 3ch Turbo depth input, false = 1ch grayscale
side: both                       # "left", "right", or "both"

epochs: 100
batch_size: 16
lr: 1e-4
weight_decay: 1e-5
amp: true                        # mixed-precision training

hf_weight: 0.1                   # Laplacian high-frequency loss weight (0 = off)
mask_alpha: 2.0                  # contact-region loss upweighting (0 = off)

test_split: 0.1
val_split: 0.1
seed: 42
```

### Run inference on a dataset

```bash
python D2T/scripts/D2T_inference.py
```

Configure via `D2T/cfg/inference_unet.yaml`. Key fields:

```yaml
checkpoint: /path/to/best.pt
base: /path/to/dataset/
outdir: /path/to/inference_output/
split: test                      # "train", "val", "test", or "all"
save_panels: true
limit: -1                        # max samples to process (-1 = all)
```

### Use `UNetInference` in your own code

```python
from D2T.inference.unet_inference import UNetInference
import numpy as np

inferencer = UNetInference("path/to/best.pt")

# From a numpy depth image (H, W) or (H, W, C)
depth = np.load("depth.npy")
tactile_rgb = inferencer.predict_numpy(depth)   # returns (H, W, 3) uint8

# From a batch tensor [B, C, H, W] in [0, 1]
y_hat = inferencer.predict(x_tensor)            # returns [B, 3, H, W]
```

---

## Documentation

### Overview

D2T predicts background-subtracted Digit tactile images from depth patches. The tactile target is computed by subtracting a free (no-contact) reference frame from the raw sensor image, leaving only the deformation induced by contact. This isolates the touch signal from lighting and sensor baseline variation. The model's task is mechanistically image-to-image, but semantically it is learning the implicit mapping from surface geometry to contact force distribution. The model is a standard UNet trained with L1 loss and optional auxiliary losses to sharpen fine detail and upweight contact regions.

---

### Directory Structure

```
D2T/
├── models/
│   ├── unet.py              # UNet architecture
│   └── i2t_model.py         # Legacy imagine2touch encoder-decoder (reference)
├── inference/
│   └── unet_inference.py    # UNetInference — load checkpoint, run predictions
├── D2t_utils/
│   └── unet_utils.py        # set_seed, ensure_dir, psnr
└── scripts/
    ├── train_unet.py        # Training script with WandB logging
    └── D2T_inference.py     # Batch inference and metrics script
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
wandb
tqdm
```

---

### Model (`models/unet.py`)

Standard UNet with skip connections.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `in_ch` | `1` | Input channels — `1` for grayscale depth, `3` for Turbo colormap |
| `out_ch` | `3` | Output channels (RGB tactile image) |
| `base` | `128` | Base channel count — doubles at each encoder level |
| `bilinear` | `True` | Use bilinear upsampling; `False` uses transposed convolutions |

Architecture: 4 encoder levels (MaxPool + DoubleConv), bottleneck, 4 decoder levels (Upsample/ConvTranspose + skip concat + DoubleConv), sigmoid output head. All outputs are in `[0, 1]`.

---

### Inference (`inference/unet_inference.py`)

#### `UNetInference`

```python
UNetInference(checkpoint_path, device=None)
```

Loads a saved checkpoint and reconstructs the model. Device auto-selects CUDA if available.

| Method | Input | Output |
|--------|-------|--------|
| `predict(x)` | `[B, C, H, W]` tensor in `[0,1]` | `[B, 3, H, W]` tensor in `[0,1]` |
| `predict_numpy(depth, normalize=True)` | numpy `(H,W)` or `(H,W,C)` | numpy `(H,W,3)` uint8 |
| `predict_loader(loader, output_dir, save_panels, limit)` | DataLoader yielding `(x, y, meta)` | `(mean_l1, mean_psnr)` |

`predict_loader` optionally saves:
- `output_dir/predictions/` — individual predicted PNGs named `{idx}_side-{side}_frame-{frame}.png`
- `output_dir/panels/` — side-by-side `[depth | GT | pred]` grids per batch

---

### Training (`scripts/train_unet.py`)

The training loop uses AdamW with optional AMP (mixed precision). Best checkpoint is saved by lowest validation L1.

**Loss function:**

```
loss = L1(pred, target)
     + hf_weight  × LaplacianL1(pred, target)   # sharpens edges/texture
     + (weighted by contact mask if mask_alpha > 0)
```

- **Laplacian high-frequency loss** — applies a 4-connected discrete Laplacian to both prediction and ground truth, then computes L1 on the filtered images. This penalises blurry predictions at edges and fine texture.
- **Contact mask weighting** — derives a binary mask from the depth input (non-zero pixels = contact). Contact pixels are upweighted by `1 + mask_alpha` in both the L1 and Laplacian losses.
- **Paired horizontal flip** augmentation is applied during training with probability 0.5.

**Outputs per run** (under `outdir/<timestamp>/`):

| Path | Contents |
|------|----------|
| `checkpoints/best.pt` | Best model by validation L1 |
| `hparams.json` | Full training config |
| `samples/epoch_NNN.png` | Sample prediction grids per epoch |
| `panels/val/epoch_NNN/` | Side-by-side batch panels |
| `preds/val/epoch_NNN/` | Individual predictions |
| `preds/test/final/` | Final test predictions from best checkpoint |

All runs are logged to **WandB** under project `depth_to_touch`, group `touch_utn`.

---

### Legacy Model (`models/i2t_model.py`)

`imagine2touch_model` is an earlier encoder-decoder from the Imagine2Touch line of work. It encodes a visual image (via a small CNN) into a shared embedding and decodes to both a tactile reading vector and a reconstructed image. Retained here as a reference; the active model for D2T is the UNet.

---

### Utilities (`D2t_utils/unet_utils.py`)

| Function | Description |
|----------|-------------|
| `set_seed(seed)` | Fix Python, NumPy, and PyTorch RNG seeds |
| `ensure_dir(path)` | Create directory (and parents) if it does not exist |
| `psnr(x, y)` | Peak signal-to-noise ratio for tensors in `[0,1]`, mean over batch |
