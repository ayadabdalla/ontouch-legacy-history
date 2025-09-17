# smoke_vis_example.py
from __future__ import annotations
import argparse
import random
from pathlib import Path

import numpy as np
import torch
import cv2
#create empty cv2 window to avoid errors on some platforms
cv2.namedWindow("Depth (Turbo)  |  Digit RGB", cv2.WINDOW_NORMAL)

# make sure this import matches where you saved the dataset class
from ontouch_dataset import DepthToTouchDataset


def tensor_to_bgr_depth(x: torch.Tensor) -> np.ndarray:
    """
    Convert depth tensor [1,H,W] or [3,H,W] in [0,1] to BGR uint8 for display.
    - If 1-channel: use TURBO colormap (as in your viewer).
    - If 3-channel: assume RGB, convert to BGR.
    """
    x = x.detach().cpu()
    if x.ndim != 3:
        raise ValueError(f"Expected [C,H,W], got {tuple(x.shape)}")
    C, H, W = x.shape
    if C == 1:
        img8 = (x.squeeze(0).clamp(0, 1) * 255).round().to(torch.uint8).numpy()
        bgr = cv2.applyColorMap(img8, cv2.COLORMAP_TURBO)
        return bgr
    elif C == 3:
        rgb = (x.clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    else:
        raise ValueError("Depth tensor must be 1 or 3 channels.")


def tensor_to_bgr_rgb(x: torch.Tensor) -> np.ndarray:
    """
    Convert RGB tensor [3,H,W] in [0,1] to BGR uint8 for display.
    """
    x = x.detach().cpu().clamp(0, 1)
    rgb = (x.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def put_label(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.6
    thickness = 1
    pad = 8
    # draw a translucent box behind text for readability
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    cv2.rectangle(out, (5, 5), (5 + tw + 2 * pad, 5 + th + 2 * pad), (0, 0, 0), -1)
    overlay = out.copy()
    alpha = 0.4
    cv2.addWeighted(overlay, alpha, out, 1 - alpha, 0, out)
    cv2.putText(out, text, (5 + pad, 5 + th + pad), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return out


def interactive_view(ds: DepthToTouchDataset, max_show: int = 24) -> None:
    print(f"[viewer] dataset size: {len(ds)}")
    indices = list(range(len(ds)))
    random.shuffle(indices)
    shown = 0

    for i in indices:
        x, y, meta = ds[i]
        depth_bgr = tensor_to_bgr_depth(x)
        digit_bgr = tensor_to_bgr_rgb(y)

        # make same size
        H = min(depth_bgr.shape[0], digit_bgr.shape[0])
        W = min(depth_bgr.shape[1], digit_bgr.shape[1])
        depth_bgr = cv2.resize(depth_bgr, (W, H), interpolation=cv2.INTER_AREA)
        digit_bgr = cv2.resize(digit_bgr, (W, H), interpolation=cv2.INTER_AREA)

        # concat and label
        panel = cv2.hconcat([depth_bgr, digit_bgr])
        label = f"side={meta['side']}  frame={meta['frame_idx']}  lo={meta['lo']*1000:.0f}mm  hi={meta['hi']*1000:.0f}mm"
        panel = put_label(panel, label)

        cv2.imshow("Depth (Turbo)  |  Digit RGB", panel)
        key = cv2.waitKey(0)
        if key == 27:  # ESC
            break

        shown += 1
        if shown >= max_show:
            break

    cv2.destroyAllWindows()


def save_grid(ds: DepthToTouchDataset, out_path: Path, num: int = 12, cols: int = 4) -> None:
    import math
    # collect samples
    idxs = list(range(len(ds)))
    random.shuffle(idxs)
    idxs = idxs[:num]

    # build rows: each sample occupies 2 rows (depth, digit)
    rows = math.ceil(num / cols)
    # fetch first sample to size the tiles
    x0, y0, _ = ds[idxs[0]]
    tile_h = y0.shape[1]
    tile_w = y0.shape[2]

    # pre-allocate blank canvas (BGR)
    tile_h_px = tile_h
    tile_w_px = tile_w
    grid_h = rows * 2 * tile_h_px
    grid_w = cols * tile_w_px
    canvas = np.zeros((grid_h, grid_w, 3), dtype=np.uint8)

    for k, ds_idx in enumerate(idxs):
        r = (k // cols)
        c = (k % cols)

        x, y, meta = ds[ds_idx]
        depth_bgr = tensor_to_bgr_depth(x)
        digit_bgr = tensor_to_bgr_rgb(y)

        depth_bgr = cv2.resize(depth_bgr, (tile_w_px, tile_h_px), interpolation=cv2.INTER_AREA)
        digit_bgr = cv2.resize(digit_bgr, (tile_w_px, tile_h_px), interpolation=cv2.INTER_AREA)

        depth_bgr = put_label(depth_bgr, f"{meta['side']} #{meta['frame_idx']}  lo={meta['lo']*1000:.0f} hi={meta['hi']*1000:.0f} mm")
        digit_bgr = put_label(digit_bgr, "Digit")

        r0 = (r * 2) * tile_h_px
        r1 = r0 + tile_h_px
        r2 = r1 + tile_h_px
        c0 = c * tile_w_px
        c1 = c0 + tile_w_px

        canvas[r0:r1, c0:c1] = depth_bgr
        canvas[r1:r2, c0:c1] = digit_bgr

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)
    print(f"[grid] saved to: {out_path}")


def main():
    ap = argparse.ArgumentParser(description="Visualize Depth->Touch dataset samples.")
    ap.add_argument("--base", type=str, required=True, help="Recording base folder")
    ap.add_argument("--resize", type=int, nargs=2, metavar=("W", "H"), default=(256, 256),
                    help="Resize (W H) for both input and target")
    ap.add_argument("--contact-max-m", type=float, default=0.04)
    ap.add_argument("--far-clip-m", type=float, default=10.0)
    ap.add_argument("--side", choices=["left", "right", "both"], default="both")
    ap.add_argument("--require-both-contact", action="store_true", default=True)
    ap.add_argument("--use-colormap", action="store_true", help="Use 3-ch Turbo input directly from dataset")
    ap.add_argument("--max-show", type=int, default=24, help="Max samples to step through interactively")
    ap.add_argument("--grid", type=str, default="", help="If set, save a grid PNG to this path")
    args = ap.parse_args()

    ds = DepthToTouchDataset(
        base=args.base,
        contact_max_m=args.contact_max_m,
        far_clip_m=args.far_clip_m,
        side=args.side,
        require_both_contact=args.require_both_contact,
        rotate_180=True,
        use_colormap=args.use_colormap,
        resize_to=tuple(args.resize),
    )

    if args.grid:
        save_grid(ds, Path(args.grid), num=min(len(ds), 12), cols=4)
    else:
        interactive_view(ds, max_show=args.max_show)


if __name__ == "__main__":
    main()
