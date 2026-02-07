"""
Extract SAM3D features from RGB-D recordings.

For each frame, builds a 3D pointmap from depth data using camera intrinsics,
runs SAM3D inference on the masked object, and saves outputs as NPZ files.
"""

import argparse
import os

import cv2
import numpy as np
import open3d as o3d
import torch
from omegaconf import OmegaConf

from notebook.inference import Inference


CAMERA_OPTIONS = ["orbbec", "rs_D405", "rs_D435"]
DEPTH_SCALE_MM_TO_M = 1000.0
MAX_DEPTH_M = 3.0


def to_numpy(x):
    """Convert torch tensor to numpy array."""
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return x


def build_pointmap(depth, mask, fx, fy, cx, cy, depth_scale=DEPTH_SCALE_MM_TO_M, max_depth=MAX_DEPTH_M):
    """
    Build a 3D pointmap from depth image using pinhole camera model.

    Args:
        depth: Depth image (H, W) in millimeters
        mask: Binary mask (H, W) for the object of interest
        fx, fy, cx, cy: Camera intrinsic parameters
        depth_scale: Factor to convert depth to meters
        max_depth: Maximum valid depth in meters

    Returns:
        pointmap: (H, W, 3) array with XYZ coordinates, NaN for invalid pixels
    """
    z = depth.astype(np.float32) / depth_scale
    z[~np.isfinite(z)] = 0.0
    z[z <= 0.0] = 0.0
    z[z > max_depth] = 0.0

    H, W = z.shape
    u, v = np.meshgrid(np.arange(W), np.arange(H))

    x = (u - cx) * z / fx
    y = (v - cy) * z / fy

    pointmap = np.stack([x, y, z], axis=-1)
    pointmap[~mask] = np.nan
    pointmap[z == 0] = np.nan

    return pointmap


def save_point_cloud(pointmap, output_path):
    """Save valid points from pointmap as PLY file."""
    points = pointmap.reshape(-1, 3)
    valid_points = points[~np.isnan(points).any(axis=1)]

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(valid_points)
    o3d.io.write_point_cloud(output_path, pcd)


def process_recording(
    base_dir,
    camera,
    pipeline_cfg,
    controller_cfg_path,
    start_idx=0,
    save_pointclouds=False,
):
    """
    Process all frames in a recording directory.

    Args:
        base_dir: Path to extracted recording directory
        camera: Camera type (orbbec, rs_D405, rs_D435)
        pipeline_cfg: Path to SAM3D pipeline config
        controller_cfg_path: Path to controller config with camera intrinsics
        start_idx: Frame index to start processing from
        save_pointclouds: Whether to save intermediate PLY point clouds
    """
    cfg = OmegaConf.load(controller_cfg_path)
    fx = cfg.CAMERA_INTRINSICS[camera].fx
    fy = cfg.CAMERA_INTRINSICS[camera].fy
    cx = cfg.CAMERA_INTRINSICS[camera].cx
    cy = cfg.CAMERA_INTRINSICS[camera].cy

    sam3d = Inference(pipeline_cfg, compile=False)
    print("SAM3D initialized")

    rgb_dir = os.path.join(base_dir, f"{camera}_color_images")
    depth_path = os.path.join(base_dir, f"{camera}_depth_data", f"{camera}_depth_data.npy")
    mask_path = os.path.join(base_dir, "segmentation_masks", "segmentation_masks.npy")
    out_dir = os.path.join(base_dir, "sam3D_output")

    os.makedirs(out_dir, exist_ok=True)
    if save_pointclouds:
        pcd_dir = os.path.join(base_dir, "point_clouds")
        os.makedirs(pcd_dir, exist_ok=True)

    depth_all = np.load(depth_path, allow_pickle=True)
    mask_all = np.load(mask_path, allow_pickle=True)

    print(f"Depth frames: {len(depth_all)}")
    print(f"Mask frames: {len(mask_all)}")

    rgb_files = sorted(
        f for f in os.listdir(rgb_dir)
        if f.endswith((".png", ".jpg", ".jpeg"))
    )

    processed = 0
    skipped = 0

    for idx, fname in enumerate(rgb_files):
        if idx < start_idx:
            continue

        frame_id = os.path.splitext(fname)[0]
        out_path = os.path.join(out_dir, f"{frame_id}.npz")

        if os.path.exists(out_path):
            skipped += 1
            continue

        rgb_bgr = cv2.imread(os.path.join(rgb_dir, fname))
        if rgb_bgr is None:
            skipped += 1
            continue
        rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)

        depth = depth_all[idx]
        mask_dict = mask_all[idx]
        mask = mask_dict.get(camera, None)

        if mask is None or not isinstance(mask, np.ndarray):
            skipped += 1
            continue

        mask = mask.astype(bool)
        pointmap = build_pointmap(depth, mask, fx, fy, cx, cy)

        valid_mask = np.isfinite(pointmap[..., 2]) & mask
        if not np.any(valid_mask):
            skipped += 1
            continue

        if save_pointclouds:
            pcd_path = os.path.join(pcd_dir, f"{frame_id}.ply")
            save_point_cloud(pointmap, pcd_path)

        pointmap_t = torch.from_numpy(pointmap).float()
        sam_out = sam3d(image=rgb, mask=mask, pointmap=pointmap_t)

        sam_out_np = {k: to_numpy(v) for k, v in sam_out.items()}
        np.savez_compressed(out_path, **sam_out_np)

        processed += 1
        print(f"[SAM3D] frame {idx:04d}")

    print(f"\nProcessed: {processed}")
    print(f"Skipped: {skipped}")
    print(f"Output: {out_dir}")


def main():
    parser = argparse.ArgumentParser(description="Extract SAM3D features from RGB-D recordings")
    parser.add_argument("base_dir", help="Path to extracted recording directory")
    parser.add_argument(
        "--camera", "-c",
        choices=CAMERA_OPTIONS,
        default="orbbec",
        help="Camera type (default: orbbec)"
    )
    parser.add_argument(
        "--pipeline-cfg",
        default="/home/opid30up/sam-3d-objects/checkpoints/hf-download/checkpoints/pipeline.yaml",
        help="Path to SAM3D pipeline config"
    )
    parser.add_argument(
        "--controller-cfg",
        default="../collection/config/interactive_controller_cfg.yaml",
        help="Path to controller config with camera intrinsics"
    )
    parser.add_argument(
        "--start-idx", "-s",
        type=int,
        default=0,
        help="Frame index to start processing from"
    )
    parser.add_argument(
        "--save-pointclouds",
        action="store_true",
        help="Save intermediate PLY point clouds"
    )
    args = parser.parse_args()

    process_recording(
        base_dir=args.base_dir,
        camera=args.camera,
        pipeline_cfg=args.pipeline_cfg,
        controller_cfg_path=args.controller_cfg,
        start_idx=args.start_idx,
        save_pointclouds=args.save_pointclouds,
    )


if __name__ == "__main__":
    main()
