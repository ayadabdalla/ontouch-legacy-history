import os
import cv2
import numpy as np
import torch
from omegaconf import OmegaConf
from notebook.inference import Inference
from scipy.spatial.transform import Rotation as R


cfg = OmegaConf.load("../collection/config/interactive_controller_cfg.yaml")
PIPELINE_CFG = "/home/opid30up/sam-3d-objects/checkpoints/hf-download/checkpoints/pipeline.yaml"

sam3d = Inference(PIPELINE_CFG, compile=False)

camlist = ["orbbec", "rs_D405", "rs_D435"]
cam = camlist[int(input("Press the camera type (0: orbbec, 1: rs_D405, 2: rs_D435): "))]

fx = cfg.CAMERA_INTRINSICS[cam].fx
fy = cfg.CAMERA_INTRINSICS[cam].fy
cx = cfg.CAMERA_INTRINSICS[cam].cx
cy = cfg.CAMERA_INTRINSICS[cam].cy

DEPTH_SCALE = 1000.0 if cam != "rs_D405" else 10000.0

print("SAM3D Initialized")


ROOT_DIR = "/home/opid30up/ontouch/data/recordings"

STRAWBERRY_DIRS = sorted(
    d for d in os.listdir(ROOT_DIR)
    if d.startswith("Strawberry_")
)

print("\nAvailable strawberries:")
for i, s in enumerate(STRAWBERRY_DIRS):
    print(f"  [{i}] {s}")

start_idx_input = input(
    "\nEnter starting strawberry index (press Enter to start from 0): "
).strip()

START_IDX = int(start_idx_input) if start_idx_input else 0
assert 0 <= START_IDX < len(STRAWBERRY_DIRS)

STRAWBERRY_DIRS = STRAWBERRY_DIRS[START_IDX:]


# ---------------- CONSTANTS ---------------- #

IGNORE_KEYS = {
    "mesh",
    "glb",
}

# >>>>>>>>>>> ADDED <<<<<<<<<<<
MIN_MASK_PIXELS = 50
MIN_VALID_DEPTH_PIXELS = 20
# >>>>>>>>>>> ADDED <<<<<<<<<<<


# ---------------- UTILS ---------------- #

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


# ---------------- MAIN LOOP ---------------- #

for strawberry in STRAWBERRY_DIRS:

    strawberry_path = os.path.join(ROOT_DIR, strawberry)
    extracted_dirs = [
        d for d in os.listdir(strawberry_path)
        if d.startswith("extracted_recording")
    ]

    if not extracted_dirs:
        continue

    BASE_DIR = os.path.join(strawberry_path, extracted_dirs[0])
    print(f"\nProcessing {strawberry}")

    if cam == "orbbec":
        RGB_DIR = os.path.join(BASE_DIR, "orbbec_color_images")
        DEPTH_PATH = os.path.join(BASE_DIR, "orbbec_depth_data", "orbbec_depth_data.npy")
    elif cam == "rs_D405":
        RGB_DIR = os.path.join(BASE_DIR, "rsD405_color_images")
        DEPTH_PATH = os.path.join(BASE_DIR, "rsD405_depth_data", "rsD405_depth_data.npy")
    else:
        RGB_DIR = os.path.join(BASE_DIR, "rsD435_color_images")
        DEPTH_PATH = os.path.join(BASE_DIR, "rsD435_depth_data", "rsD435_depth_data.npy")

    MASK_DIR = os.path.join(BASE_DIR, "sam3_masks")
    OUT_DIR = os.path.join(BASE_DIR, f"sam3D_output_{cam}")
    PER_FRAME_DIR = os.path.join(OUT_DIR, "per_frame")
    os.makedirs(PER_FRAME_DIR, exist_ok=True)

    depth_all = np.load(DEPTH_PATH, allow_pickle=True)

    rgb_files = sorted(
        f for f in os.listdir(RGB_DIR)
        if f.endswith((".png", ".jpg", ".jpeg"))
    )

    for idx, fname in enumerate(rgb_files):

        per_frame_path = os.path.join(PER_FRAME_DIR, f"frame_{idx:06d}.npy")
        if os.path.exists(per_frame_path):
            continue

        frame_entry = {cam: None}

        if idx <= 30:
            # all_frames.append(frame_entry)
            continue

        rgb_path = os.path.join(RGB_DIR, fname)
        rgb_bgr = cv2.imread(rgb_path)
        if rgb_bgr is None:
            continue

        rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)

        mask_path = os.path.join(MASK_DIR, f"{idx:05d}_mask.png")
        if not os.path.exists(mask_path):
            continue

        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            continue

        mask = mask > 0

        # >>>>>>>>>>> MASK FILTER 1: minimum mask area <<<<<<<<<<<
        if np.count_nonzero(mask) < MIN_MASK_PIXELS:
            continue
        # >>>>>>>>>>> END <<<<<<<<<<<

        depth = depth_all[idx]
        z = depth.astype(np.float32) / DEPTH_SCALE
        z[(~np.isfinite(z)) | (z <= 0) | (z > 3.0)] = 0.0

        # >>>>>>>>>>> MASK FILTER 2: minimum valid depth pixels <<<<<<<<<<<
        valid_depth_mask = mask & (z > 0)
        if np.count_nonzero(valid_depth_mask) < MIN_VALID_DEPTH_PIXELS:
            continue
        # >>>>>>>>>>> END <<<<<<<<<<<

        H, W = z.shape
        u, v = np.meshgrid(np.arange(W), np.arange(H))
        x = (u - cx) * z / fx
        y = (v - cy) * z / fy

        pointmap = np.stack([x, y, z], axis=-1)
        pointmap[~mask] = np.nan
        pointmap[z == 0] = np.nan

        sam_out = sam3d(
            image=rgb,
            mask=mask,
            pointmap=torch.from_numpy(pointmap).float(),
        )

        sam_out_np = {
            k: to_numpy(v)
            for k, v in sam_out.items()
            if k not in IGNORE_KEYS
        }

        if "translation" in sam_out_np and "rotation" in sam_out_np:
            sam_out_np["pose_matrix"] = quat_trans_to_matrix_scipy(
                sam_out_np["rotation"].reshape(-1)[:4],
                sam_out_np["translation"].reshape(-1)[:3],
            )
        else:
            sam_out_np["pose_matrix"] = None

        frame_entry[cam] = sam_out_np
        np.save(per_frame_path, frame_entry)

        print(f"[SAM3D] {strawberry} frame {idx:04d}")

    print(f"[SAVED] {strawberry} SAM3D results to {OUT_DIR}")
