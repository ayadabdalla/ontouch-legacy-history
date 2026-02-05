import os
import cv2
import numpy as np
import torch
from omegaconf import OmegaConf
from notebook.inference import Inference
import open3d as o3d
from scipy.spatial.transform import Rotation as R


# -------------------------------------------------
# CONFIG
# -------------------------------------------------
cfg = OmegaConf.load("../collection/config/interactive_controller_cfg.yaml")
PIPELINE_CFG = "/home/opid30up/sam-3d-objects/checkpoints/hf-download/checkpoints/pipeline.yaml"

sam3d = Inference(
    PIPELINE_CFG,
    compile=False,
)

camlist = ["orbbec", "rs_D405", "rs_D435"]
cam = camlist[int(input("Press the camera type (0: orbbec, 1: rs_D405, 2: rs_D435): "))]

fx = cfg.CAMERA_INTRINSICS[cam].fx
fy = cfg.CAMERA_INTRINSICS[cam].fy
cx = cfg.CAMERA_INTRINSICS[cam].cx
cy = cfg.CAMERA_INTRINSICS[cam].cy

print("SAM3D Initialized")


# -------------------------------------------------
# PATHS
# -------------------------------------------------
BASE_DIR = "/home/opid30up/ontouch/data/soft_objects/Strawberry_3/extracted_recording_1763487548"

if cam == "orbbec":
    RGB_DIR = os.path.join(BASE_DIR, "orbbec_color_images")
    DEPTH_PATH = os.path.join(BASE_DIR, "orbbec_depth_data", "orbbec_depth_data.npy")
elif cam == "rs_D405":
    RGB_DIR = os.path.join(BASE_DIR, "rsD405_color_images")
    DEPTH_PATH = os.path.join(BASE_DIR, "rsD405_depth_data", "rsD405_depth_data.npy")
elif cam == "rs_D435":
    RGB_DIR = os.path.join(BASE_DIR, "rsD435_color_images")
    DEPTH_PATH = os.path.join(BASE_DIR, "rsD435_depth_data", "rsD435_depth_data.npy")

MASK_PATH = os.path.join(BASE_DIR, "segmentation_masks", "segmentation_masks.npy")

OUT_DIR = os.path.join(BASE_DIR, f"sam3D_output_{cam}")
os.makedirs(OUT_DIR, exist_ok=True)

PER_FRAME_DIR = os.path.join(OUT_DIR, "per_frame")
os.makedirs(PER_FRAME_DIR, exist_ok=True)


# -------------------------------------------------
# LOAD DATA
# -------------------------------------------------
depth_all = np.load(DEPTH_PATH, allow_pickle=True)
mask_all = np.load(MASK_PATH, allow_pickle=True)

print(f"number of depth frames: {len(depth_all)}")
print(f"number of mask frames: {len(mask_all)}")

DEPTH_SCALE = 1000.0 if cam != "rs_D405" else 10000.0

rgb_files = sorted(
    f for f in os.listdir(RGB_DIR)
    if f.endswith((".png", ".jpg", ".jpeg"))
)


# -------------------------------------------------
# HELPERS
# -------------------------------------------------
def quat_trans_to_matrix_scipy(q, t):
    R_mat = R.from_quat(q).as_matrix()
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = R_mat
    T[:3, 3] = t
    return T


def to_numpy(x):
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return x


# -------------------------------------------------
# OUTPUT CONTAINERS
# -------------------------------------------------
all_frames = []      # dense timeline (index == frame idx)
valid_frames = []    # only successful SAM3D frames

processed = 0
skipped = 0


# -------------------------------------------------
# MAIN LOOP
# -------------------------------------------------
for idx, fname in enumerate(rgb_files):

    frame_entry = {cam: None}

    # skip warmup frames
    if idx <= 5:
        all_frames.append(frame_entry)
        continue

    rgb_path = os.path.join(RGB_DIR, fname)
    rgb_bgr = cv2.imread(rgb_path)
    if rgb_bgr is None:
        skipped += 1
        all_frames.append(frame_entry)
        continue

    rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)

    depth = depth_all[idx]
    mask_dict = mask_all[idx]
    mask = mask_dict.get(cam, None)

    if mask is None or not isinstance(mask, np.ndarray):
        skipped += 1
        all_frames.append(frame_entry)
        continue

    mask = mask.astype(bool)

    # depth processing
    z = depth.astype(np.float32) / DEPTH_SCALE
    z[~np.isfinite(z)] = 0.0
    z[z <= 0.0] = 0.0
    z[z > 3.0] = 0.0

    H, W = z.shape
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy

    pointmap = np.stack([x, y, z], axis=-1)
    pointmap[~mask] = np.nan
    pointmap[z == 0] = np.nan

    valid_points = np.isfinite(pointmap[..., 2]) & mask
    if not np.any(valid_points):
        skipped += 1
        all_frames.append(frame_entry)
        continue

    pointmap_t = torch.from_numpy(pointmap).float()

    # -------------------------------------------------
    # SAM3D
    # -------------------------------------------------
    sam_out = sam3d(
        image=rgb,
        mask=mask,
        pointmap=pointmap_t,
    )

    sam_out_np = {k: to_numpy(v) for k, v in sam_out.items()}

    if "translation" in sam_out_np and "rotation" in sam_out_np:
        t = sam_out_np["translation"].reshape(-1)[:3]
        q = sam_out_np["rotation"].reshape(-1)[:4]
        sam_out_np["pose_matrix"] = quat_trans_to_matrix_scipy(q, t)
    else:
        sam_out_np["pose_matrix"] = None

    frame_entry[cam] = sam_out_np
    all_frames.append(frame_entry)

    # -------------------------------------------------
    # SAVE PER-FRAME
    # -------------------------------------------------
    per_frame_path = os.path.join(
        PER_FRAME_DIR, f"frame_{idx:06d}.npy"
    )
    np.save(per_frame_path, frame_entry)

    # -------------------------------------------------
    # SAVE COMPACT LIST
    # -------------------------------------------------
    valid_frames.append({
        "frame_idx": idx,
        cam: sam_out_np
    })

    processed += 1
    print(f"[SAM3D] frame {idx:04d}")


# -------------------------------------------------
# SAVE INTEGRATED FILES
# -------------------------------------------------
all_frames_path = os.path.join(OUT_DIR, "sam3D_all_frames.npy")
np.save(all_frames_path, all_frames)

valid_frames_path = os.path.join(OUT_DIR, "sam3D_valid_frames.npy")
np.save(valid_frames_path, valid_frames)

print("\n================ SUMMARY ================")
print(f"Processed frames : {processed}")
print(f"Skipped frames   : {skipped}")
print(f"Timeline saved   : {all_frames_path}")
print(f"Compact saved    : {valid_frames_path}")
print(f"Per-frame dir    : {PER_FRAME_DIR}")
print("========================================")
