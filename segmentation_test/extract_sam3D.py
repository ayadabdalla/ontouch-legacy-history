import os
import cv2
import numpy as np
import torch
from omegaconf import OmegaConf
from notebook.inference import Inference, load_single_mask
import open3d as o3d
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

# change the path accordingly for every recording
BASE_DIR = "/home/opid30up/ontouch/data/soft_objects/Strawberry_0/extracted_recording_1763481457"

RGB_DIR = os.path.join(BASE_DIR, "orbbec_color_images")
DEPTH_PATH = os.path.join(BASE_DIR, "orbbec_depth_data", "orbbec_depth_data.npy")
MASK_PATH  = os.path.join(BASE_DIR, "segmentation_masks", "segmentation_masks.npy")

OUT_DIR = os.path.join(BASE_DIR, "without_pointmap/sam3D_output")
os.makedirs(OUT_DIR, exist_ok=True)

depth_all = np.load(DEPTH_PATH, allow_pickle=True)
mask_all  = np.load(MASK_PATH, allow_pickle=True)

print(f"number of depth frames: {len(depth_all)}")
print(f"number of mask frames: {len(mask_all)}")


DEPTH_SCALE = 1000.0    # Orbbec depth: mm → meters   ##need to change

rgb_files = sorted(
    f for f in os.listdir(RGB_DIR)
    if f.endswith((".png", ".jpg", ".jpeg"))
)

processed = 0
skipped = 0

# MAIN LOOP 
for idx, fname in enumerate(rgb_files):
    if idx<= 253:
        continue
    frame_id = os.path.splitext(fname)[0]

    out_path = os.path.join(OUT_DIR, frame_id + ".npz")
    if os.path.exists(out_path):
        skipped += 1
        continue

    rgb_path = os.path.join(RGB_DIR, fname)
    rgb_bgr = cv2.imread(rgb_path)
    if rgb_bgr is None:
        skipped += 1
        continue
    rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)

    depth = depth_all[idx]
    mask_dict = mask_all[idx]
    mask = mask_dict.get("orbbec", None)

    if (
        mask is None
        or not isinstance(mask, np.ndarray)
        # or mask.ndim != 2
        # or not mask.any()
    ):
        skipped += 1
        continue

    mask = mask.astype(bool)
    # print(depth.astype(np.float32) )

    #  BUILD POINTMAP 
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

    valid_points = pointmap.view(np.ndarray)
    valid_points = valid_points.reshape(-1, 3)
    valid_points = valid_points[~np.isnan(valid_points).any(axis=1)] 

    pcd = o3d.geometry.PointCloud()
    # breakpoint()
    pcd.points = o3d.utility.Vector3dVector(valid_points)

    # Save the point cloud to a PLY file
    o3d.io.write_point_cloud(f"point_cloud/output_pointcloud {idx}.ply", pcd)
    # pointmap = torch.from_numpy(pointmap).float()

    pointmap_t = torch.from_numpy(pointmap).float()

    # SAM3D 
    # with torch.no_grad():
    # from notebook.inference import Inference, ready_gaussian_for_video_rendering, render_video, load_image, load_single_mask, display_image, make_scene, interactive_visualizer
    # PATH = "/home/opid30up/sam-3d-objects/notebook"
    # IMAGE_PATH = f"{PATH}/images/shutterstock_stylish_kidsroom_1640806567/image.png"
    # IMAGE_NAME = os.path.basename(os.path.dirname(IMAGE_PATH))
    # image = load_image(IMAGE_PATH)
    # mask = load_single_mask(os.path.dirname(IMAGE_PATH), index=14) 
    sam_out = sam3d(
            image=rgb,
            mask=mask,
            # seed=0,
            pointmap=pointmap_t,
        )
    # sam_out = sam3d(
    #         image=image,
    #         mask=mask,
    #         seed=0,
    #     )

    # breakpoint()
    def to_numpy(x):
        if torch.is_tensor(x):
            return x.detach().cpu().numpy()
        return x
    
    sam_out_np = {k: to_numpy(v) for k, v in sam_out.items()}

    out_path = os.path.join(OUT_DIR, frame_id + ".npz")
    np.savez_compressed(out_path, **sam_out_np)
   
    processed += 1
    print(f"[SAM3D] frame {idx:04d}")

print(f"Processed frames : {processed}")
print(f"Skipped frames   : {skipped}")
print(f"Output folder    : {OUT_DIR}")
