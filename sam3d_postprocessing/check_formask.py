import os
import cv2
import numpy as np
import torch
from omegaconf import OmegaConf
from notebook.inference import Inference, load_single_mask
import open3d as o3d
from scipy.spatial.transform import Rotation as R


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

BASE_DIR = "/home/opid30up/ontouch/data/soft_objects/Strawberry_1/extracted_recording_1763481945"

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

depth_all = np.load(DEPTH_PATH, allow_pickle=True)
mask_all = np.load(MASK_PATH, allow_pickle=True)

print(f"number of depth frames: {len(depth_all)}")
print(f"number of mask frames: {len(mask_all)}")

if cam == "orbbec":
    DEPTH_SCALE = 1000.0
elif cam == "rs_D435":
    DEPTH_SCALE = 1000.0
elif cam == "rs_D405":
    DEPTH_SCALE = 10000.0

rgb_files = sorted(
    f for f in os.listdir(RGB_DIR)
    if f.endswith((".png", ".jpg", ".jpeg"))
)

processed = 0
skipped = 0

def quat_trans_to_matrix_scipy(q, t):
    """
    q: (4,) quaternion in (x, y, z, w)
    t: (3,) translation
    returns: (4,4) pose matrix
    """
    R_mat = R.from_quat(q).as_matrix()  # SciPy handles normalization

    T = np.eye(4)
    T[:3, :3] = R_mat
    T[:3, 3] = t
    return T


# ---- NEW: container for all frames ----
all_frames = {}

# MAIN LOOP
for idx, fname in enumerate(rgb_files):
    if idx <= 5:
        continue

    frame_id = os.path.splitext(fname)[0]
    

    rgb_path = os.path.join(RGB_DIR, fname)
    rgb_bgr = cv2.imread(rgb_path)
    if rgb_bgr is None:
        skipped += 1
        
        continue

    rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)

    depth = depth_all[idx]
    mask_dict = mask_all[idx]
    mask = mask_dict.get(cam, None)

    if mask is None or not isinstance(mask, np.ndarray):
        skipped += 1
        
        continue

    mask = mask.astype(bool)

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
        
        continue

    valid_points = pointmap.reshape(-1, 3)
    valid_points = valid_points[~np.isnan(valid_points).any(axis=1)]

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(valid_points)

    o3d.io.write_point_cloud(f"point_cloud/output_pointcloud_{idx}.ply", pcd)

    pointmap_t = torch.from_numpy(pointmap).float()

    sam_out = sam3d(
    image=rgb,
    mask=mask,
    pointmap=pointmap_t,
)

    def to_numpy(x):
        if torch.is_tensor(x):
            return x.detach().cpu().numpy()
        return x

    sam_out_np = {k: to_numpy(v) for k, v in sam_out.items()}

   
    if "translation" in sam_out_np and "rotation" in sam_out_np:
        t = sam_out_np["translation"]      # (3,)
        q = sam_out_np["rotation"]         # (4,) (x, y, z, w)

        pose_matrix = quat_trans_to_matrix_scipy(q, t)
        sam_out_np["pose_matrix"] = pose_matrix

    all_frames[frame_id] = sam_out_np

    processed += 1
    print(f"[SAM3D] frame {idx:04d}")

#SAVE EVERYTHING ONCE
final_out_path = os.path.join(
    OUT_DIR,
    f"sam3D_all_frames.npy"
)

np.save(final_out_path, all_frames)

print(f"Processed frames : {processed}")
print(f"Skipped frames   : {skipped}")
print(f"Saved to         : {final_out_path}")
