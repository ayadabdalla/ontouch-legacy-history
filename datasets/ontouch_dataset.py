# depth_to_touch_dataset.py
from __future__ import annotations
import os
from glob import glob
from pathlib import Path
from typing import List, Tuple, Optional, Literal, Dict

import numpy as np
import cv2
from PIL import Image
import imageio.v3 as iio

import cv2
import numpy as np

# cv2.namedWindow("x (input) | y (target)", cv2.WINDOW_NORMAL)
import torch
from torch.utils.data import Dataset
from torchvision import transforms as T


# ---------- I/O helpers (same semantics as your script) ----------
def read_depth_png(path: str, far_clip_m: float = 10.0) -> np.ndarray:
    """
    Read 16-bit PNG depth saved in millimeters; return float32 in meters with NaN for invalid.
    Invalid = zeros OR large sentinels (>= far_clip_m).
    """
    depth_mm = iio.imread(path).astype(np.uint16)
    depth_m = depth_mm.astype(np.float32) / 1000.0
    invalid = (depth_mm == 0) | (depth_m >= far_clip_m)
    depth_m[invalid] = np.nan
    return depth_m


def list_depth_files(folder: str, cam_tag: str) -> List[str]:
    return sorted(glob(os.path.join(folder, f"*{cam_tag}*_*_depth.png")),
                  key=lambda p: os.path.basename(p))


def _normalize_depth_01(d: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """
    Per-frame normalization over valid (non-NaN) pixels (1–99th percentiles).
    Returns (H,W) float32 in [0,1], with NaNs set to 0. Also returns (lo, hi) used.
    """
    valid = np.isfinite(d)
    if valid.sum() == 0:
        H, W = d.shape
        return np.zeros((H, W), np.float32), 0.0, 1.0
    vals = d[valid]
    lo, hi = np.percentile(vals, [1, 99]).astype(np.float32)
    if hi <= lo:
        hi = lo + 1e-6
    norm = np.clip((d - lo) / (hi - lo), 0, 1).astype(np.float32)
    norm[~valid] = 0.0
    return norm, float(lo), float(hi)


def _depth_to_turbo_rgb(norm01: np.ndarray) -> np.ndarray:
    """
    Map [0,1] grayscale to Turbo colormap (uint8 RGB). Input (H,W) -> output (H,W,3).
    """
    img8 = (norm01 * 255.0).round().astype(np.uint8)
    bgr = cv2.applyColorMap(img8, cv2.COLORMAP_TURBO)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb


def _rotate_180_np(img: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.flip(np.flip(img, axis=0), axis=1))


def _rotate_180_pil(img: Image.Image) -> Image.Image:
    # PIL 180° rotate via transpose is exact and fast
    return img.transpose(Image.ROTATE_180)


def _safe_min_len(*seq_lens: int) -> int:
    return int(min(seq_lens)) if seq_lens else 0


def _contact_indices(depth_paths: List[str], contact_max_m: float, far_clip_m: float) -> List[int]:
    """
    'Contact' if median(valid) <= contact_max_m, where valid = finite after far-clip masking.
    Computed lazily by scanning depth files once during Dataset init.
    """
    idxs = []
    for i, p in enumerate(depth_paths):
        d = read_depth_png(p, far_clip_m=far_clip_m)
        valid = np.isfinite(d)
        if valid.sum() == 0:
            continue
        if 0.0 <= float(np.median(d[valid])) <= contact_max_m:
            idxs.append(i)
    return idxs


class DepthToTouchDataset(Dataset):
    """
    Dataset producing pairs (normalized depth -> digit image) after filtering for contact.

    Each item is:
        x: Tensor [C,H,W], depth normalized per-frame. If use_colormap=False -> C=1; else C=3 (Turbo RGB).
        y: Tensor [3,H,W], RGB Digit image (float in [0,1]).
        meta: dict with { 'side': 'left'|'right', 'frame_idx': int, 'lo': float, 'hi': float, 
                         'depth_path': str, 'digit_path': str, 'recon_index': int, 'fitness': float }

    By default, it yields samples for BOTH sides but only at frames where BOTH sides are in contact (intersection).
    Set side='left' or 'right' to restrict; set require_both_contact=False to allow per-side contact filtering.
    """

    def __init__(
        self,
        base: str,
        cam_folder: Optional[str] = None,
        digit1_folder: Optional[str] = None,  # RIGHT
        digit2_folder: Optional[str] = None,  # LEFT
        contact_max_m: float = 0.04,
        far_clip_m: float = 10.0,
        side: Literal["left", "right", "both"] = "both",
        require_both_contact: bool = True,
        subtract_background: bool = True,
        rotate_180: bool = True,
        use_colormap: bool = False,
        resize_to: Optional[Tuple[int, int]] = None,  # (W, H). If None, keep native Digit size.
        input_transform: Optional[T.Compose] = None,  # applied to depth image (PIL or tensor-ready)
        target_transform: Optional[T.Compose] = None, # applied to Digit image
    ):
        super().__init__()
        base = str(base)
        self.cam_folder = cam_folder or str(Path(base) / "cam_renders")
        self.digit1_folder = digit1_folder or str(Path(base) / "digit1_frames")  # RIGHT
        self.digit2_folder = digit2_folder or str(Path(base) / "digit2_frames")  # LEFT

        self.contact_max_m = float(contact_max_m)
        self.far_clip_m = float(far_clip_m)
        self.side = side
        self.require_both_contact = bool(require_both_contact)
        self.rotate_180 = bool(rotate_180)
        self.use_colormap = bool(use_colormap)
        self.resize_to = resize_to
        self.subtract_background = subtract_background

        # Default transforms (ToTensor in [0,1]); leave color normalization to caller if desired.
        self.input_transform = input_transform
        self.target_transform = target_transform
        if self.input_transform is None:
            self.input_transform = T.ToTensor()  # handles 1- or 3-channel PIL/ndarray
        if self.target_transform is None:
            self.target_transform = T.ToTensor()

        # ---- Load manifest for recon_index and fitness ----
        manifest_path = Path(self.cam_folder) / "manifest.npz"
        if manifest_path.exists():
            self.manifest = np.load(manifest_path)
            print(f"[dataset] loaded manifest from {manifest_path}")
            # Debug: print available keys
            print(f"[dataset] manifest keys: {list(self.manifest.keys())}")
        else:
            self.manifest = None
            print(f"[dataset] no manifest found at {manifest_path}")

        # ---- Gather file lists ----
        self.left_depth_paths  = list_depth_files(self.cam_folder,  "cam_left")
        self.right_depth_paths = list_depth_files(self.cam_folder,  "cam_right")
        self.digit2_paths = sorted(glob(os.path.join(self.digit2_folder, "*")))  # LEFT
        self.digit1_paths = sorted(glob(os.path.join(self.digit1_folder, "*")))  # RIGHT

        # Align lengths defensively
        n_left  = _safe_min_len(len(self.left_depth_paths),  len(self.digit2_paths))
        n_right = _safe_min_len(len(self.right_depth_paths), len(self.digit1_paths))
        self.left_depth_paths  = self.left_depth_paths[:n_left]
        self.digit2_paths      = self.digit2_paths[:n_left]
        self.right_depth_paths = self.right_depth_paths[:n_right]
        self.digit1_paths      = self.digit1_paths[:n_right]

        # ---- Compute contact indices (scan once) ----
        L_idx = _contact_indices(self.left_depth_paths,  self.contact_max_m, self.far_clip_m)
        R_idx = _contact_indices(self.right_depth_paths, self.contact_max_m, self.far_clip_m)

        if self.require_both_contact:
            valid_frame_idxs = sorted(set(L_idx) & set(R_idx))
        else:
            # Per-side logic: we'll validate again when building the (side,idx) pairs.
            valid_frame_idxs = sorted(set(L_idx) | set(R_idx))

        # ---- Build (side, i) sample list ----
        self.samples: List[Tuple[str, int]] = []
        for i in valid_frame_idxs:
            if self.side in ("left", "both") and i < n_left and (not self.require_both_contact and i in L_idx or self.require_both_contact):
                self.samples.append(("left", i))
            if self.side in ("right", "both") and i < n_right and (not self.require_both_contact and i in R_idx or self.require_both_contact):
                self.samples.append(("right", i))

        if len(self.samples) == 0:
            raise RuntimeError(
                "No samples after contact filtering. "
                f"Check folders and thresholds (contact_max_m={self.contact_max_m}, require_both_contact={self.require_both_contact})."
            )

    def subtract_background_rgb(self, y: torch.Tensor, y_bg: torch.Tensor | None) -> torch.Tensor:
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
    
    def get_original_nth_bg_by_side(self, nth: int = 3) -> dict:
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
            if self.resize_to is not None:
                W, H = self.resize_to
                digit_img = digit_img.resize((W, H), Image.BILINEAR)
            # target_transform defaults to ToTensor() -> [3,H,W] in [0,1]
            return self.target_transform(digit_img).detach().cpu()

        # LEFT uses digit2_paths
        if hasattr(self, "digit2_paths") and 0 <= idx < len(self.digit2_paths):
            bg[("left",)] = _load_digit_as_tensor(self.digit2_paths[idx])

        # RIGHT uses digit1_paths
        if hasattr(self, "digit1_paths") and 0 <= idx < len(self.digit1_paths):
            bg[("right",)] = _load_digit_as_tensor(self.digit1_paths[idx])

        return bg
    
    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        side, i = self.samples[idx]

        if side == "left":
            depth_path = self.left_depth_paths[i]
            digit_path = self.digit2_paths[i]  # LEFT = digit2
        else:
            depth_path = self.right_depth_paths[i]
            digit_path = self.digit1_paths[i]  # RIGHT = digit1

        # --- Load and normalize depth (H,W) -> (C,H,W) tensor ---
        d_m = read_depth_png(depth_path, far_clip_m=self.far_clip_m)
        norm01, lo, hi = _normalize_depth_01(d_m)

        if self.rotate_180:
            norm01 = _rotate_180_np(norm01)

        if self.use_colormap:
            # (H,W,3) RGB uint8 -> PIL
            rgb = _depth_to_turbo_rgb(norm01)
            depth_img = Image.fromarray(rgb, mode="RGB")
        else:
            # 1-ch grayscale -> PIL so ToTensor() yields [1,H,W]
            gray8 = (norm01 * 255.0).round().astype(np.uint8)
            depth_img = Image.fromarray(gray8, mode="L")

        # --- Load Digit target ---
        digit_img = Image.open(digit_path).convert("RGB")
        # if self.rotate_180:
        #     digit_img = _rotate_180_pil(digit_img)

        # --- Resize (both) to same resolution if requested ---
        if self.resize_to is not None:
            W, H = self.resize_to
            depth_img = depth_img.resize((W, H), Image.BILINEAR)
            digit_img = digit_img.resize((W, H), Image.BILINEAR)

        # --- To tensors ---
        x = self.input_transform(depth_img)   # [1 or 3, H, W], float in [0,1]
        y = self.target_transform(digit_img)  # [3, H, W], float in [0,1]
        if self.subtract_background:
            y_bg = self.get_original_nth_bg_by_side(nth=3).get((side,), None)
            y = self.subtract_background_rgb(y, y_bg)  # bg-subtracted

        # --- Build metadata dict ---
        meta: Dict[str, object] = dict(
            side=side,
            frame_idx=i,
            lo=lo,
            hi=hi,
            depth_path=depth_path,
            digit_path=digit_path,
        )

        # --- Add recon_index and fitness from manifest if available ---
        if self.manifest is not None:
            try:
                # Assuming manifest has arrays indexed by frame number
                # Common keys might be: 'recon_index', 'fitness', 'poses', 'fitnesses'S
                # Adjust these key names based on your actual manifest structure
                if 'recon_index' in self.manifest and i < len(self.manifest['recon_index']):
                    meta['recon_index'] = int(self.manifest['recon_index'][i])
                elif 'recon_index' in self.manifest and i < len(self.manifest['recon_index']):
                    meta['recon_index'] = int(self.manifest['recon_index'][i])
                
                if 'fitness' in self.manifest and i < len(self.manifest['fitness']):
                    meta['fitness'] = float(self.manifest['fitness'][i])
                elif 'fitnesses' in self.manifest and i < len(self.manifest['fitnesses']):
                    meta['fitness'] = float(self.manifest['fitnesses'][i])
                
                if 'pose_source' in self.manifest and i < len(self.manifest['pose_source']):
                    meta['pose_source'] = str(self.manifest['pose_source'][i])
            except (IndexError, KeyError, ValueError) as e:
                # If there's an issue accessing manifest data, just skip adding these fields
                pass

        return x, y, meta


# ---------- tiny smoke test (optional) ----------
if __name__ == "__main__":
    base = "/mnt/dataset_drive/ayad/data/recordings/soft_objects/Strawberry_5/extracted_recording_1760002816"
    ds = DepthToTouchDataset(
        base=base,
        contact_max_m=0.04,
        far_clip_m=10.0,
        side="both",
        require_both_contact=True,
        rotate_180=True,
        use_colormap=False,           # set True to use 3-ch Turbo inputs
        resize_to=(256, 256),
    )
    print("len:", len(ds))
    for idx in range(len(ds)):
        x, y, meta = ds[idx]
        print(f"Sample {idx}:")
        print("x:", x.shape, x.dtype, x.min().item(), x.max().item())
        print("y:", y.shape, y.dtype, y.min().item(), y.max().item())
        print("meta:", meta)
        # display both images side-by-side using OpenCV

        x_img = x[0].cpu().numpy() if x.shape[0] == 1 else x.permute(1, 2, 0).cpu().numpy()
        y_img = y.permute(1, 2, 0).cpu().numpy()

        if x.shape[0] == 1:  # Grayscale input
            x_img = (x_img * 255).astype(np.uint8)
            x_img = cv2.cvtColor(x_img, cv2.COLOR_GRAY2BGR)
        else:  # RGB input
            x_img = (x_img * 255).astype(np.uint8)

        y_img = (y_img * 255).astype(np.uint8)

        combined = np.hstack((x_img, y_img))
        cv2.imshow("x (input) | y (target)", combined)
        cv2.waitKey(0)
        cv2.destroyAllWindows()