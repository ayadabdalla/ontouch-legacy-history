"""
Runs SAM-3D inference on the single clearest-view frame per recording — the
frame with the highest distance-normalised, non-occluded mask coverage — as
determined by best_frame_per_camera/best_frames.json (produced by
retrieve_closest_frame_with_highest_n_per_camera.py).

Data layout expected:
    <DATA_ROOT>/
        .../
            extracted_<timestamp>/
                best_frame_per_camera/
                    best_frames.json        <- {"rs_D405": {"frame_idx": N, ...}, ...}
                {cam_prefix}_color_images/
                {cam_prefix}_depth_data/{cam_prefix}_depth_data.npy
                {mask_subdir}/              <- grayscale mask PNGs named {idx:05d}_mask.png

Outputs (written to {extracted_recording_dir}/sam3D_output_{cam}/per_frame/):
    frame_{idx:06d}.npy  --  dict {cam: sam_out_np}, where sam_out_np is the raw SAM-3D
                             output dict plus a derived "pose_matrix" (float32, 4x4) assembled
                             from the "translation" (3,) and "rotation" (4,) quaternion fields.
"""
import json
import os
import cv2
import numpy as np
import torch
from pathlib import Path
from omegaconf import OmegaConf
from notebook.inference import Inference
from scipy.spatial.transform import Rotation as R

scfg = OmegaConf.load(Path(__file__).parent.parent.joinpath("config").joinpath("offline_inference_sam3D_full_output.yaml"))
cfg = OmegaConf.load(scfg.camera_cfg)

sam3d = Inference(scfg.pipeline_cfg, compile=False)

cam = "rs_D405"

intr = cfg.CAMERA_INTRINSICS[cam]
fx, fy, cx, cy = intr.fx, intr.fy, intr.cx, intr.cy
DEPTH_SCALE = scfg.depth_scale[cam]

print("SAM3D Initialized")

DATA_ROOT = "/mnt/air_lab_drive/ayad/ontouch_data"
SKIP_CATEGORIES = {"berry", "orange", "banana"}


def _find_extracted_dirs(root):
    for dirpath, dirnames, _ in os.walk(root):
        for d in sorted(dirnames):
            if d.startswith("extracted_"):
                yield os.path.join(dirpath, d)


# Build list of (base_dir, recording_label, clearest_frame_idx)
RECORDING_DIRS = []
for base_dir in _find_extracted_dirs(DATA_ROOT):
    parts = base_dir.split(os.sep)
    if any(p in SKIP_CATEGORIES for p in parts):
        continue
    best_json = os.path.join(base_dir, "best_frame_per_camera", "best_frames.json")
    if not os.path.exists(best_json):
        continue
    with open(best_json) as _f:
        _best = json.load(_f)
    if cam not in _best:
        continue
    RECORDING_DIRS.append((base_dir, os.path.basename(base_dir), _best[cam]["frame_idx"]))

print(f"Found {len(RECORDING_DIRS)} recordings with clearest-view frames for {cam}")


def quat_trans_to_matrix_scipy(q, t):
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = R.from_quat(q).as_matrix()
    T[:3, 3] = t
    return T


def to_numpy(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else x


for base_dir, recording_label, clearest_frame_idx in RECORDING_DIRS:
    BASE_DIR = base_dir
    print(f"\nProcessing {recording_label}  (clearest frame: {clearest_frame_idx})")

    p = scfg.cam_dir_prefix[cam]
    RGB_DIR = os.path.join(BASE_DIR, f"{p}_color_images")
    DEPTH_PATH = os.path.join(BASE_DIR, f"{p}_depth_data", f"{p}_depth_data.npy")
    MASK_DIR = os.path.join(BASE_DIR, scfg.mask_subdir)
    OUT_DIR = os.path.join(BASE_DIR, f"sam3D_output_{cam}")
    PER_FRAME_DIR = os.path.join(OUT_DIR, "per_frame")

    per_frame_path = os.path.join(PER_FRAME_DIR, f"frame_{clearest_frame_idx:06d}.npy")
    if os.path.exists(per_frame_path):
        print(f"  [skip] already exists: {per_frame_path}")
        continue

    os.makedirs(PER_FRAME_DIR, exist_ok=True)

    rgb_files = sorted(f for f in os.listdir(RGB_DIR) if f.endswith((".png", ".jpg", ".jpeg")))
    if clearest_frame_idx >= len(rgb_files):
        print(f"  [warn] clearest_frame_idx={clearest_frame_idx} out of range ({len(rgb_files)} frames); skipping")
        continue

    rgb_bgr = cv2.imread(os.path.join(RGB_DIR, rgb_files[clearest_frame_idx]))
    if rgb_bgr is None:
        print(f"  [warn] could not read RGB frame {clearest_frame_idx}; skipping")
        continue
    if cam == "orbbec":
        rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
    else:
        rgb = rgb_bgr  # rs_D405 frames were saved with BGR channels in the RGB slots (cv2.imwrite on raw BGR),
                       # so imread's BGR interpretation cancels the original swap → result is correct RGB

    mask_path = os.path.join(MASK_DIR, f"{clearest_frame_idx:05d}_mask.png")
    if not os.path.exists(mask_path):
        print(f"  [warn] mask not found: {mask_path}; skipping")
        continue
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        print(f"  [warn] could not read mask; skipping")
        continue
    mask = mask > 0

    depth_all = np.load(DEPTH_PATH, allow_pickle=True)
    z = depth_all[clearest_frame_idx].astype(np.float32) / DEPTH_SCALE
    z[(~np.isfinite(z)) | (z <= 0) | (z > scfg.max_depth)] = 0.0

    H, W = z.shape
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    pointmap = np.stack([(u - cx) * z / fx, (v - cy) * z / fy, z], axis=-1)
    pointmap[~mask] = np.nan
    pointmap[z == 0] = np.nan

    if not np.any(np.isfinite(pointmap[..., 2]) & mask):
        print(f"  [warn] no valid 3D points in masked region; skipping")
        continue

    sam_out = sam3d(image=rgb, mask=mask, pointmap=torch.from_numpy(pointmap).float())
    sam_out_np = {k: to_numpy(v) for k, v in sam_out.items()}

    if "translation" in sam_out_np and "rotation" in sam_out_np:
        sam_out_np["pose_matrix"] = quat_trans_to_matrix_scipy(
            sam_out_np["rotation"].reshape(-1)[:4],
            sam_out_np["translation"].reshape(-1)[:3],
        )
    else:
        sam_out_np["pose_matrix"] = None

    np.save(per_frame_path, {cam: sam_out_np})
    print(f"[SAM3D] {recording_label} frame {clearest_frame_idx:04d} -> {per_frame_path}")

print("\nDone.")
