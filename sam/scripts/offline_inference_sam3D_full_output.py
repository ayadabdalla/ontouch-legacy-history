"""
Runs SAM-3D inference on recorded object manipulation sequences and saves per-frame outputs.

The data is expected to follow the directory structure produced by the collection module:
    {root_dir}/
        {recording_dir}/
            {extracted_recording_dir}/              <- first dir matching extracted_prefix in yaml
                {cam_prefix}_color_images/          <- RGB frames (.png/.jpg)
                {cam_prefix}_depth_data/            <- depth .npy, shape (N, H, W), raw integer values
                segmentation_masks/
                    segmentation_masks_output/      <- grayscale mask .png per frame,
                                                       named frame_{idx:06d}_{cam}_mask.png

All paths, camera selection, depth scales, and filtering options are configured via
offline_inference_sam3D_full_output.yaml (loaded from the same directory as this script).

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
SKIP_CATEGORIES = {"berry"}


def _find_extracted_dirs(root):
    for dirpath, dirnames, _ in os.walk(root):
        for d in sorted(dirnames):
            if d.startswith("extracted_"):
                yield os.path.join(dirpath, d)


# Build list of (BASE_DIR, recording_label, best_frame_idx)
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


def quat_trans_to_matrix_scipy(q, t):
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = R.from_quat(q).as_matrix()
    T[:3, 3] = t
    return T


def to_numpy(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else x


for recording in RECORDING_DIRS:
    recording_path = os.path.join(scfg.root_dir, recording)
    extracted_dirs = [d for d in os.listdir(recording_path) if d.startswith(scfg.extracted_prefix)]
    if not extracted_dirs:
        continue

    BASE_DIR = os.path.join(recording_path, extracted_dirs[0])
    print(f"\nProcessing {recording}")

    p = scfg.cam_dir_prefix[cam]
    RGB_DIR = os.path.join(BASE_DIR, f"{p}_color_images")
    DEPTH_PATH = os.path.join(BASE_DIR, f"{p}_depth_data", f"{p}_depth_data.npy")
    MASK_DIR = os.path.join(BASE_DIR, scfg.mask_subdir)
    OUT_DIR = os.path.join(BASE_DIR, f"sam3D_output_{cam}")
    PER_FRAME_DIR = os.path.join(OUT_DIR, "per_frame")
    os.makedirs(PER_FRAME_DIR, exist_ok=True)

    depth_all = np.load(DEPTH_PATH, allow_pickle=True)
    rgb_files = sorted(f for f in os.listdir(RGB_DIR) if f.endswith((".png", ".jpg", ".jpeg")))
    for idx, fname in enumerate(rgb_files):
        if scfg.single_frame is not None and idx != scfg.single_frame:
            continue

        per_frame_path = os.path.join(PER_FRAME_DIR, f"frame_{idx:06d}.npy")
        if os.path.exists(per_frame_path) or idx <= scfg.warmup_frames:
            continue

        rgb_bgr = cv2.imread(os.path.join(RGB_DIR, fname))
        if rgb_bgr is None:
            continue
        if cam == "orbbec":
            rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
        else:
            rgb = rgb_bgr  # rs_D405 frames were saved with BGR channels in the RGB slots (cv2.imwrite on raw BGR),
                           # so imread's BGR interpretation cancels the original swap → result is correct RGB

        mask_path = os.path.join(MASK_DIR, f"{idx:05d}_mask.png")
        if not os.path.exists(mask_path):
            continue
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            continue
        mask = mask > 0

        z = depth_all[idx].astype(np.float32) / DEPTH_SCALE
        z[(~np.isfinite(z)) | (z <= 0) | (z > scfg.max_depth)] = 0.0

        H, W = z.shape
        u, v = np.meshgrid(np.arange(W), np.arange(H))
        pointmap = np.stack([(u - cx) * z / fx, (v - cy) * z / fy, z], axis=-1)
        pointmap[~mask] = np.nan
        pointmap[z == 0] = np.nan

        if not np.any(np.isfinite(pointmap[..., 2]) & mask):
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
        print(f"[SAM3D] {recording} frame {idx:04d}")

    print(f"[SAVED] {recording} SAM3D results to {OUT_DIR}")
