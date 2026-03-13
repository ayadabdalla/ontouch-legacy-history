# depth_to_touch_dataset.py
from __future__ import annotations
import os
from glob import glob
from pathlib import Path
from typing import List, Sequence, Tuple, Optional, Literal, Dict
import cv2
cv2.namedWindow("x (input) | y (target)", cv2.WINDOW_NORMAL)
from PIL import Image
import imageio.v3 as iio
import numpy as np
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

def get_data_paths_from_inController_collection(base_directory_address: str) -> List[str]:
    """
    Docstring for get_data_paths_from_base
    This function assumes that the data are organized in a specific directory structure, as in the interactive_controller collection recordings.
    :param base_directory_address: root of collection recording
    :type base_directory_address: str
    :return: list of data paths, that contain the extracted recordings iterations specified by the root of the recording collection
    :rtype: List[str]
    """
    file_names = []
    for root, dirs, files in os.walk(base_directory_address):
        for f in files:
            if f.endswith('.npz') and not f.startswith('manifest'): #manifest is a name artifact from the depth patch rendering script
                # Check if there's a corresponding extracted_ folder
                extracted_folder_name = f"extracted_{f.split('.')[0]}"
                extracted_folder_path = os.path.join(root, extracted_folder_name)
                
                if os.path.isdir(extracted_folder_path):
                    file_names.append(f"{root}/{extracted_folder_name}")

    # sort file names
    file_names.sort()
    return file_names

class DepthToTouchDataset(Dataset):
    """
    Dataset producing pairs (normalized depth -> digit image) after filtering for contact.

    Each item is:
        x: Tensor [C,H,W], depth normalized per-frame. If use_colormap=False -> C=1; else C=3 (Turbo RGB).
        y: Tensor [3,H,W], RGB Digit image (float in [0,1]).
        meta: dict with { 'side': 'left'|'right', 'frame_idx': int, 'lo': float, 'hi': float, 
                         'depth_path': str, 'digit_path': str, 'recording_frame_idx': int, 'fitness': float }

    By default, it yields samples for BOTH sides but only at frames where BOTH sides are in contact (intersection).
    Set side='left' or 'right' to restrict; set require_both_contact=False to allow per-side contact filtering.
    """

    def __init__(
        self,
        base_directory_address: str | Sequence[str],
        depth_patch_renders_folder: Optional[str] = None,
        digit1_folder: Optional[str] = None,  # RIGHT
        digit2_folder: Optional[str] = None,  # LEFT
        contact_max_m: float = 0.04,
        far_clip_m: float = 10.0,
        side: Literal["left", "right", "both"] = "both",
        require_both_contact: bool = True,
        subtract_background: bool = True,
        bg_frame: int = 3,
        rotate_180: bool = True,
        use_colormap: bool = False,
        resize_to: Optional[Tuple[int, int]] = None,
        input_transform: Optional[T.Compose] = None,
        target_transform: Optional[T.Compose] = None,
    ):
        super().__init__()

        # Normalize base(s) to a list
        if isinstance(base_directory_address, (str, Path)):
            base_addresses = get_data_paths_from_inController_collection(str(base_directory_address))
        else:
            base_addresses = []
            for b in base_directory_address:
                base_addresses.extend(get_data_paths_from_inController_collection(str(b)))
        self.contact_max_m = float(contact_max_m)
        self.far_clip_m = float(far_clip_m)
        self.side = side
        self.require_both_contact = bool(require_both_contact)
        self.rotate_180 = bool(rotate_180)
        self.use_colormap = bool(use_colormap)
        self.resize_to = resize_to
        self.subtract_background = subtract_background
        self.bg_frame = int(bg_frame)

        # Default transforms
        self.input_transform = input_transform or T.ToTensor()
        self.target_transform = target_transform or T.ToTensor()

        # ---- Storage for concatenated data ----
        self.left_depth_paths_all  = []
        self.right_depth_paths_all = []
        self.digit2_paths_all = []  # LEFT
        self.digit1_paths_all = []  # RIGHT
        self.samples: List[Tuple[str, int]] = []
        self.manifests = []
        self.manifest_paths = []
        self.iteration_sizes = {}  # number of samples per base per sensor side
        # ---- Iterate over all bases ----
        for j,base_path in enumerate(base_addresses): # TODO: handle multiple directiry structures
            print(f"[dataset] found data folder: {base_path}")
            contact_depth_patches_dir    = depth_patch_renders_folder    or str(Path(base_path) / "cam_renders")
            digit1_dir = digit1_folder or str(Path(base_path) / "digit1_frames")
            digit2_dir = digit2_folder or str(Path(base_path) / "digit2_frames")

            # Load manifest (optional)
            manifest_path = Path(contact_depth_patches_dir) / "manifest.npz"
            if manifest_path.exists():
                self.manifest_paths.append(str(manifest_path))
                manifest = np.load(manifest_path,allow_pickle=True)
                manifest = {k: manifest[k][...] for k in manifest}
                self.manifests.append(manifest)
                print(f"[dataset] loaded manifest from {manifest_path}")
            else:
                print(f"[dataset] no manifest found at {manifest_path}")

            # Gather files
            left_depth_paths  = list_depth_files(contact_depth_patches_dir,  "cam_left")
            right_depth_paths = list_depth_files(contact_depth_patches_dir,  "cam_right")
            digit2_paths = sorted(glob(os.path.join(digit2_dir, "*")))
            digit1_paths = sorted(glob(os.path.join(digit1_dir, "*")))

            # Index spaces are different:
            #   frame_idx   (0..M-1) — sequential counter of *saved* rendered depth patches.
            #               Some robot-trajectory frames are skipped (no valid ICP pose),
            #               so M ≤ total trajectory frames.
            #   recording_frame_idx — for each saved depth patch i, manifest['recording_frame_idx'][i] gives
            #               the original recording-frame number that was used for rendering.
            #               DIGIT images are stored by recording-frame number, so
            #               digit_paths[recording_frame_idx[i]] is the DIGIT frame captured at the
            #               same moment as depth patch i.  Using digit_paths[i] would select
            #               a wrong (misaligned) DIGIT frame whenever any frames were skipped.
            n_left   = len(left_depth_paths)
            n_right  = len(right_depth_paths)
            n_digit2 = len(digit2_paths)
            n_digit1 = len(digit1_paths)

            # Compute contact indices (depth patches only)
            L_idx = _contact_indices(left_depth_paths,  self.contact_max_m, self.far_clip_m)
            R_idx = _contact_indices(right_depth_paths, self.contact_max_m, self.far_clip_m)
            if self.require_both_contact:
                valid_frame_idxs = sorted(set(L_idx) & set(R_idx))
            else:
                valid_frame_idxs = sorted(set(L_idx) | set(R_idx))

            if j == 0:
                left_offset   = 0
                right_offset  = 0
                digit2_offset = 0
                digit1_offset = 0
            else:
                left_offset   = len(self.left_depth_paths_all)
                right_offset  = len(self.right_depth_paths_all)
                digit2_offset = len(self.digit2_paths_all)
                digit1_offset = len(self.digit1_paths_all)

            # Append paths
            self.left_depth_paths_all.extend(left_depth_paths)
            self.right_depth_paths_all.extend(right_depth_paths)
            self.digit2_paths_all.extend(digit2_paths)
            self.digit1_paths_all.extend(digit1_paths)

            # Build sample list.  Each sample stores digit_global_idx = digit_offset + recording_frame_idx[i]
            # so __getitem__ can look up the DIGIT image by recording-frame number rather than
            # by the depth-patch sequential position i.
            for i in valid_frame_idxs:
                recording_frame_idx = int(manifest['recording_frame_idx'][i]) if (
                    manifest is not None and 'recording_frame_idx' in manifest and i < len(manifest['recording_frame_idx'])
                ) else i
                if self.side in ("left", "both") and i < n_left and recording_frame_idx < n_digit2 and (
                    not self.require_both_contact and i in L_idx or self.require_both_contact
                ):
                    self.samples.append(("left", left_offset + i, i, base_path, manifest, digit2_offset + recording_frame_idx))
                if self.side in ("right", "both") and i < n_right and recording_frame_idx < n_digit1 and (
                    not self.require_both_contact and i in R_idx or self.require_both_contact
                ):
                    self.samples.append(("right", right_offset + i, i, base_path, manifest, digit1_offset + recording_frame_idx))
            
            self.iteration_sizes[base_path] = {
                "left": len([s for s in self.samples if s[0] == "left" and s[1] >= left_offset and s[1] < left_offset + n_left]),
                "right": len([s for s in self.samples if s[0] == "right" and s[1] >= right_offset and s[1] < right_offset + n_right]),
                "sum": len([s for s in self.samples if (s[1] >= left_offset and s[1] < left_offset + n_left) or (s[1] >= right_offset and s[1] < right_offset + n_right)]),
            }

        # ---- Final consistency checks ----
        if len(self.samples) == 0:
            raise RuntimeError(
                "No samples after contact filtering across all bases. "
                f"Check folders and thresholds (contact_max_m={self.contact_max_m}, require_both_contact={self.require_both_contact})."
            )

        print(f"[dataset] total samples across all bases: {len(self.samples)}")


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
    
    def get_original_nth_bg_by_side(self, nth: int = 3,base_path =None) -> dict:
        """
        Load the Nth (1-based counting) Digit frame per side from the ORIGINAL file lists,
        ignoring contact filtering. Returns {('left',): y_left, ('right',): y_right}
        where y_* are [3,H,W] float tensors in [0,1], on CPU, with the same
        preprocessing as in DepthToTouchDataset.__getitem__ for 'y'.
        """
        from PIL import Image

        global_idx = nth - 1  # 0-based
        bg = {}

        # Helper to load one side with dataset's target transform & sizing
        def _load_digit_as_tensor(digit_path: str):
            digit_img = Image.open(digit_path).convert("RGB")
            if self.resize_to is not None:
                W, H = self.resize_to
                digit_img = digit_img.resize((W, H), Image.BILINEAR)
            # target_transform defaults to ToTensor() -> [3,H,W] in [0,1]
            return self.target_transform(digit_img).detach().cpu()

        # LEFT uses digit2_paths
        if hasattr(self, "digit2_paths_all") and 0 <= global_idx < len(self.digit2_paths_all):
            digit2_path = f"{base_path}/digit2_frames/{os.path.basename(self.digit2_paths_all[global_idx])}"
            bg[("left",)] = _load_digit_as_tensor(digit2_path)

        # RIGHT uses digit1_paths
        if hasattr(self, "digit1_paths_all") and 0 <= global_idx < len(self.digit1_paths_all):
            digit1_path = f"{base_path}/digit1_frames/{os.path.basename(self.digit1_paths_all[global_idx])}"
            bg[("right",)] = _load_digit_as_tensor(digit1_path)

        return bg
    
    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        side, i, index_in_set, set_path, manifest, digit_global_idx = self.samples[idx]

        if side == "left":
            depth_path = self.left_depth_paths_all[i]
            digit_path = self.digit2_paths_all[digit_global_idx]  # digit2 = LEFT; global idx = recording_frame_idx into full recording
        else:
            depth_path = self.right_depth_paths_all[i]
            digit_path = self.digit1_paths_all[digit_global_idx]  # digit1 = RIGHT; global idx = recording_frame_idx into full recording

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
        y_bg = self.get_original_nth_bg_by_side(nth=self.bg_frame, base_path=set_path).get((side,), None)
        if self.subtract_background:
            y = self.subtract_background_rgb(y, y_bg)  # bg-subtracted

        # --- Build metadata dict ---
        meta: Dict[str, object] = dict(
            side=side,
            frame_idx=index_in_set,  # depth-patch position (0..M-1); overridden below with recording_frame_idx (recording frame) if available
            lo=lo,
            hi=hi,
            depth_path=depth_path,
            digit_path=digit_path,
        )
        for mi, mpath in enumerate(self.manifest_paths):
            if set_path in mpath:
                set_index = mi
                break
        # get set_index from set_path
        if manifest is not None:
            try:
                # Assuming manifest has arrays indexed by frame number
                meta['background'] = y_bg
                meta['set_path'] = set_path
                meta['set_index']  = set_index
                if 'recording_frame_idx' in manifest.keys() and index_in_set < len(manifest['recording_frame_idx']):
                    meta['recording_frame_idx'] = int(manifest['recording_frame_idx'][index_in_set])
                    meta['frame_idx'] = meta['recording_frame_idx']  # override with recording-frame number so frame_idx always refers to the same timeline as the DIGIT images
                
                if 'fitness' in manifest.keys() and index_in_set < len(manifest['fitness']):
                    meta['fitness'] = float(manifest['fitness'][index_in_set])

                if 'icp_rmse' in manifest.keys() and index_in_set < len(manifest['icp_rmse']):
                    meta['icp_rmse'] = float(manifest['icp_rmse'][index_in_set])

                if 'pose_source' in manifest.keys() and index_in_set < len(manifest['pose_source']):
                    meta['pose_source'] = str(manifest['pose_source'][index_in_set])
            except (IndexError, KeyError, ValueError) as e:
                # If there's an issue accessing manifest data, just skip adding these fields
                pass
        meta["dataset_idx"] = idx

        return x, y, meta


# ---------- tiny smoke test (optional) ----------
if __name__ == "__main__":
    base = "/home/opid30up/ontouch/data/recordings"
    ds = DepthToTouchDataset(
        base_directory_address=base,
        contact_max_m=0.02,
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

        x_img = x[0].cpu().numpy() if x.shape[0] == 1 else x.permute(1, 2, 0).cpu().numpy()
        y_img = y.permute(1, 2, 0).cpu().numpy()

        if x.shape[0] == 1:  # Grayscale input
            x_img = (x_img * 255).astype(np.uint8)
            x_img = cv2.cvtColor(x_img, cv2.COLOR_GRAY2BGR)
        else:  # RGB input
            x_img = (x_img * 255).astype(np.uint8)

        y_img = (y_img * 255).astype(np.uint8)

        combined = np.hstack((x_img, y_img))
        # display both images side-by-side using OpenCV
        cv2.imshow("x (input) | y (target)", combined)
        cv2.waitKey(0)
        cv2.destroyAllWindows()