import os
import cv2
import numpy as np
import torch
from omegaconf import OmegaConf
from notebook.inference import Inference
import open3d as o3d
import trimesh
import json


# ---------------- CONFIG ----------------
CFG_PATH = "../collection/config/interactive_controller_cfg.yaml"
PIPELINE_CFG = "/home/opid30up/sam-3d-objects/checkpoints/hf-download/checkpoints/pipeline.yaml"


cfg = OmegaConf.load(CFG_PATH)


sam3d = Inference(
    PIPELINE_CFG,
    compile=False,
)


print("SAM3D Initialized")


# ---------------- CAMERA INTRINSICS ----------------
camlist = ["orbbec", "rs_D405", "rs_D435"]
cam = camlist[int(input("Press camera type (0: orbbec, 1: rs_D405, 2: rs_D435): "))]


fx = cfg.CAMERA_INTRINSICS[cam].fx
fy = cfg.CAMERA_INTRINSICS[cam].fy
cx = cfg.CAMERA_INTRINSICS[cam].cx
cy = cfg.CAMERA_INTRINSICS[cam].cy


DEPTH_SCALE = 10000.0 if cam != "orbbec" else 1000.0  # depth in mm → meters


# ---------------- PATHS ----------------
BASE_DIR = "/home/opid30up/ontouch/sam3d_postprocessing/test_results/kiwi"  # CHANGE THIS TO YOUR DATA FOLDER


RGB_DIR   = os.path.join(BASE_DIR, "images")
MASK_DIR  = os.path.join(BASE_DIR, "masks")
DEPTH_DIR = os.path.join(BASE_DIR, "depth")  # depth_*.npy stored here


OUT_DIR = os.path.join(BASE_DIR, "sam3D_output")
os.makedirs(OUT_DIR, exist_ok=True)


# ---------------- UTIL ----------------
def to_numpy(x):
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return x


# ---------------- FRAME LIST ----------------
rgb_files = sorted(
    f for f in os.listdir(RGB_DIR)
    if f.endswith((".png", ".jpg", ".jpeg"))
)


processed, skipped = 0, 0


# ---------------- MAIN LOOP ----------------
for fname in rgb_files:
    frame_id = os.path.splitext(fname)[0].split("_")[-1]

    rgb_path   = os.path.join(RGB_DIR, f"image_{frame_id}.png")
    mask_path  = os.path.join(MASK_DIR, f"mask_{frame_id}.png")
    depth_path = os.path.join(DEPTH_DIR, f"depth_{frame_id}.npy")

    FRAME_DIR = os.path.join(OUT_DIR, f"frame_{frame_id}")
    mesh_file = os.path.join(FRAME_DIR, "mesh.obj")

    # ---------- SKIP IF ALREADY PROCESSED ----------
    if os.path.exists(mesh_file):
        print(f"[SKIP] frame {frame_id} already processed")
        skipped += 1
        continue

    os.makedirs(FRAME_DIR, exist_ok=True)

    # ---------- LOAD RGB ----------
    rgb_bgr = cv2.imread(rgb_path)
    if rgb_bgr is None:
        skipped += 1
        continue
    rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)

    # ---------- LOAD MASK ----------
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        skipped += 1
        continue
    mask = mask > 0

    # ---------- LOAD DEPTH ----------
    if not os.path.exists(depth_path):
        skipped += 1
        continue

    depth = np.load(depth_path)

    # ---------- BUILD POINTMAP ----------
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

    if not np.any(np.isfinite(pointmap[..., 2])):
        skipped += 1
        continue

    pointmap_t = torch.from_numpy(pointmap).float()

    valid_pts = pointmap.reshape(-1, 3)
    valid_pts = valid_pts[~np.isnan(valid_pts).any(axis=1)]

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(valid_pts)
    o3d.io.write_point_cloud(
        os.path.join(FRAME_DIR, "pointcloud.ply"), pcd
    )

    # ---------- SAM3D ----------
    sam_out = sam3d(
        image=rgb,
        mask=mask,
        pointmap=pointmap_t,
        seed=42,
    )

    # ---------- SAVE MESH ----------
    mesh_data = sam_out["mesh"][0]

    vertices = mesh_data.vertices.detach().cpu().numpy()
    faces    = mesh_data.faces.detach().cpu().numpy()
    colors   = (
        mesh_data.vertex_attrs.detach().cpu().numpy()
        if hasattr(mesh_data, "vertex_attrs") and mesh_data.vertex_attrs is not None
        else None
    )

    mesh = trimesh.Trimesh(
        vertices=vertices,
        faces=faces,
        vertex_colors=colors,
        process=False,
    )

    # Apply scale if available
    if "scale" in sam_out:
        scale_value = to_numpy(sam_out["scale"])
        if isinstance(scale_value, np.ndarray):
            if scale_value.size == 1:
                scale_value = float(scale_value)
            elif scale_value.size == 3:
                scale_value = scale_value.flatten()[:3]
        mesh.apply_scale(scale_value)

    mesh.export(os.path.join(FRAME_DIR, "mesh.stl"))
    mesh.export(os.path.join(FRAME_DIR, "mesh.obj"))

    # ---------- SAVE POSE ----------
    pose_dict = {}
    for k in ["translation", "rotation", "scale"]:
        if k in sam_out:
            pose_dict[k] = to_numpy(sam_out[k])

    if pose_dict:
        np.savez_compressed(
            os.path.join(FRAME_DIR, "pose.npz"),
            **pose_dict
        )

    processed += 1
    print(f"[SAM3D] processed frame {frame_id}")


# ---------------- SUMMARY ----------------
print("\n================ SUMMARY ================")
print(f"Processed frames : {processed}")
print(f"Skipped frames   : {skipped}")
print(f"Output folder    : {OUT_DIR}")
print("=========================================")
