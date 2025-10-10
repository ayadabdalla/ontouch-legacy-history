from __future__ import annotations
from omegaconf import OmegaConf
import random
from pathlib import Path

import numpy as np
import torch
import cv2
#create empty cv2 window to avoid errors on some platforms
cv2.namedWindow("Depth (Turbo)  |  Digit diff  |  Digit (signal)  |  Digit BG (ref)", cv2.WINDOW_NORMAL)

# make sure this import matches where you saved the dataset class
from datasets.ontouch_dataset import DepthToTouchDataset

def group_key(meta: dict) -> tuple:
    """Group frames only by camera side."""
    return (meta.get("side"),)

def get_original_nth_bg_by_side(ds, nth: int = 3) -> dict:
    """
    Load the Nth (1-based) Digit frame per side from the ORIGINAL file lists,
    ignoring contact filtering. Returns {('left',): y_left, ('right',): y_right}
    where y_* are [3,H,W] float tensors in [0,1], on CPU, with the same
    preprocessing as in DepthToTouchDataset.__getitem__ for 'y'.
    """
    from PIL import Image

    idx = nth - 1  # 0-based
    bg = {}

    # Helper to load one side with dataset's target transform & sizing
    def _load_digit_as_tensor(digit_path: str):
        digit_img = Image.open(digit_path).convert("RGB")
        # IMPORTANT: match __getitem__: there is NO rotate_180 on digit (commented out)
        if ds.resize_to is not None:
            W, H = ds.resize_to
            digit_img = digit_img.resize((W, H), Image.BILINEAR)
        # target_transform defaults to ToTensor() -> [3,H,W] in [0,1]
        return ds.target_transform(digit_img).detach().cpu()

    # LEFT uses digit2_paths
    if hasattr(ds, "digit2_paths") and 0 <= idx < len(ds.digit2_paths):
        bg[("left",)] = _load_digit_as_tensor(ds.digit2_paths[idx])

    # RIGHT uses digit1_paths
    if hasattr(ds, "digit1_paths") and 0 <= idx < len(ds.digit1_paths):
        bg[("right",)] = _load_digit_as_tensor(ds.digit1_paths[idx])

    return bg




def subtract_background_rgb(y: torch.Tensor, y_bg: torch.Tensor | None) -> torch.Tensor:
    """
    Background-subtract Digit RGB: returns abs-diff in [0,1], shape [3,H,W].
    """
    if y_bg is None:
        return y
    if y.shape[-2:] != y_bg.shape[-2:]:
        # resize bg to match y
        y_bg = torch.from_numpy(
            cv2.resize(
                y_bg.permute(1, 2, 0).numpy(),
                (y.shape[2], y.shape[1]),
                interpolation=cv2.INTER_LINEAR,
            )
        ).permute(2, 0, 1)
    diff = (y - y_bg.to(y.device, dtype=y.dtype)).abs()
    m = diff.max()
    return (diff / m) if (m is not None and float(m) > 0) else diff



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
    """
    Place the label *below* the image (not overlayed).
    Creates a new image with an extra band for the text.
    """
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.4
    thickness = 1
    pad_v = 6  # vertical padding
    pad_h = 10 # horizontal padding

    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    text_height = th + 2 * pad_v

    # create white (or black) background for text band
    H, W = img.shape[:2]
    band = np.full((text_height, W, 3), 255, dtype=np.uint8)  # white band

    # center text horizontally
    text_x = max(pad_h, (W - tw) // 2)
    text_y = text_height - pad_v

    cv2.putText(band, text, (text_x, text_y), font, scale, (0, 0, 0), thickness, cv2.LINE_AA)

    # stack image on top of the text band
    out = np.vstack([img, band])
    return out


def interactive_view(ds: DepthToTouchDataset, max_show: int = 24) -> None:
    # uses your helper that picks the 3rd frame per group/side as the reference background
    bg_cache = get_original_nth_bg_by_side(ds, nth=3)

    print(f"[viewer] dataset size: {len(ds)}")
    indices = list(range(len(ds)))
    # random.shuffle(indices)
    shown = 0

    for i in indices:
        x, y, meta = ds[i]

        # depth unchanged
        depth_bgr = tensor_to_bgr_depth(x)

        # background reference (fixed, from cache)
        k = group_key(meta)
        y_bg = bg_cache.get(k)

        # 2) difference, 3) raw signal, 4) reference BG
        y_sub = subtract_background_rgb(y, y_bg)
        diff_bgr   = tensor_to_bgr_rgb(y_sub)                 # 2nd
        signal_bgr = tensor_to_bgr_rgb(y)                     # 3rd
        bg_bgr     = tensor_to_bgr_rgb(y_bg) if y_bg is not None else np.zeros_like(signal_bgr)  # 4th

        # match sizes across all four tiles
        H = min(depth_bgr.shape[0], diff_bgr.shape[0], signal_bgr.shape[0], bg_bgr.shape[0])
        W = min(depth_bgr.shape[1], diff_bgr.shape[1], signal_bgr.shape[1], bg_bgr.shape[1])
        depth_bgr  = cv2.resize(depth_bgr,  (W, H), interpolation=cv2.INTER_AREA)
        diff_bgr   = cv2.resize(diff_bgr,   (W, H), interpolation=cv2.INTER_AREA)
        signal_bgr = cv2.resize(signal_bgr, (W, H), interpolation=cv2.INTER_AREA)
        bg_bgr     = cv2.resize(bg_bgr,     (W, H), interpolation=cv2.INTER_AREA)

        # labels: 1) Depth, 2) Δ, 3) signal, 4) reference background
        depth_bgr  = put_label(depth_bgr,  f"Depth  |  side={meta['side']}  frame={meta['frame_idx']}")
        diff_bgr   = put_label(diff_bgr,   "Digit (abs diff)")
        signal_bgr = put_label(signal_bgr, "Digit (signal)")
        bg_bgr     = put_label(bg_bgr,     "Digit BG (ref)" if y_bg is not None else "Digit BG (ref missing)")

        panel = cv2.hconcat([depth_bgr, diff_bgr, signal_bgr, bg_bgr])

        cv2.imshow("Depth (Turbo)  |  Digit diff  |  Digit (signal)  |  Digit BG (ref)", panel)
        key = cv2.waitKey(0)
        if key == 27:  # ESC
            break

        shown += 1
        if shown >= max_show:
            break

    cv2.destroyAllWindows()


def save_grid(ds: DepthToTouchDataset, out_path: Path, num: int = 12, cols: int = 4) -> None:
    import math
    bg_cache = get_original_nth_bg_by_side(ds, nth=3)

    idxs = list(range(len(ds)))
    random.shuffle(idxs)
    idxs = idxs[:num]

    rows = math.ceil(num / cols)

    # size using Digit tile
    _, y0, _ = ds[idxs[0]]
    tile_h, tile_w = y0.shape[1], y0.shape[2]

    # each sample now uses 4 rows: Depth, Digit Δ, Digit (signal), Digit BG (ref)
    canvas = np.zeros((rows * 4 * tile_h, cols * tile_w, 3), dtype=np.uint8)

    for k_idx, ds_idx in enumerate(idxs):
        r, c = divmod(k_idx, cols)
        x, y, meta = ds[ds_idx]

        # tiles
        depth_bgr  = cv2.resize(tensor_to_bgr_depth(x), (tile_w, tile_h), interpolation=cv2.INTER_AREA)

        k = group_key(meta)
        y_bg = bg_cache.get(k)
        y_sub = subtract_background_rgb(y, y_bg)

        diff_bgr   = cv2.resize(tensor_to_bgr_rgb(y_sub), (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        signal_bgr = cv2.resize(tensor_to_bgr_rgb(y),     (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        bg_bgr     = cv2.resize(
            tensor_to_bgr_rgb(y_bg) if y_bg is not None else np.zeros_like(signal_bgr),
            (tile_w, tile_h),
            interpolation=cv2.INTER_AREA
        )

        depth_bgr  = put_label(depth_bgr,  f"Depth  |  side={meta['side']}  #{meta['frame_idx']}")
        diff_bgr   = put_label(diff_bgr,   "Digit Δ (abs diff)")
        signal_bgr = put_label(signal_bgr, "Digit (signal)")
        bg_bgr     = put_label(bg_bgr,     "Digit BG (ref, 3rd)" if y_bg is not None else "Digit BG (ref missing)")

        # row bands for this sample
        r0 = (r * 4) * tile_h
        r1 = r0 + tile_h
        r2 = r1 + tile_h
        r3 = r2 + tile_h
        r4 = r3 + tile_h
        c0 = c * tile_w
        c1 = c0 + tile_w

        canvas[r0:r1, c0:c1] = depth_bgr
        canvas[r1:r2, c0:c1] = diff_bgr
        canvas[r2:r3, c0:c1] = signal_bgr
        canvas[r3:r4, c0:c1] = bg_bgr

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)
    print(f"[grid] saved to: {out_path}")


def main():
    args = OmegaConf.load("conf/data_visualizer.yaml")
    # look for folder starting with "extracted" in args.base if args.base last part is not "extracted*"
    p = Path(args.base)
    if not p.name.startswith("extracted"):
        extracted_dirs = list(p.glob("extracted*"))
        if len(extracted_dirs) == 0:
            raise ValueError(f"No 'extracted*' directory found in {p}")
        args.base = str(extracted_dirs[0])
        print(f"[info] using extracted dir: {args.base}")
    ds = DepthToTouchDataset(
        base=args.base,
        contact_max_m=args.contact_max_m,
        far_clip_m=args.far_clip_m,
        side=args.side,
        require_both_contact=args.require_both_contact,
        subtract_background=args.subtract_background,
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
