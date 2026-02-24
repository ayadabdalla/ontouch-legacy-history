"""Offline ICP-based object pose tracking from depth + pre-computed masks.

Skips segmentation entirely — masks must already exist.
Runs ICP between each masked depth observation and a CAD/mesh model,
producing a 4×4 pose transform per frame.

Usage:
    python offline_icp_pose_tracking.py
    python offline_icp_pose_tracking.py --config conf/my_override.yaml

    # Override individual values from the command line (OmegaConf dot notation):
    python offline_icp_pose_tracking.py \
        depth_dir=/data/depth mask_dir=/data/masks mesh_path=/data/obj.ply \
        output=/data/poses.npz camera=rsD435

COORDINATE FRAMES:
    ICP runs in camera frame (centred).
    T_camera_from_cad: transforms centred CAD → camera frame (always saved).
    T_robot_from_cad:  also saved when cam2robot_path is set in config.

OUTPUT (NPZ):
    T_camera_from_cad          (N,4,4)  pose per frame in camera frame
    T_robot_from_cad           (N,4,4)  pose per frame in robot frame  [optional]
    centroid_in_camera         (N,3)    object centroid in camera frame
    icp_fitness                (N,)     ICP fitness score
    frame_idx                  (N,)     frame index (into sorted file list)
    mesh_path                  str
    cad_centroid_in_mesh_frame (3,)     original mesh centroid before centering
    cam2robot                  (4,4)    extrinsic used                 [optional]
"""

import re
import sys
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import trimesh
from omegaconf import OmegaConf
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Camera presets
# ---------------------------------------------------------------------------

CAMERA_PRESETS = {
    "rsD405": {
        "fx": 390.515, "fy": 390.041,
        "cx": 322.295, "cy": 241.648,
        "w": 640, "h": 480,
        "default_depth_scale": 1e-4,
    },
    "rsD435": {
        "fx": 606.773, "fy": 607.003,
        "cx": 324.751, "cy": 244.706,
        "w": 640, "h": 480,
        "default_depth_scale": 1e-3,
    },
    "orbbec": {
        "fx": 1124.38, "fy": 1123.93,
        "cx": 951.31,  "cy": 543.694,
        "w": 1920, "h": 1080,
        "default_depth_scale": 1e-3,
    },
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _natural_sort_key(p: Path):
    return [int(t) if t.isdigit() else t.lower()
            for t in re.split(r"(\d+)", p.name)]


def _get_file_index(p: Path) -> int:
    """Extract the first integer found in the filename stem (e.g. frame_000042.png → 42)."""
    m = re.search(r"\d+", p.stem)
    return int(m.group()) if m else -1


def load_image_folder(directory: str, extensions=(".png", ".jpg", ".tiff", ".tif")):
    """Return depth frames from a directory.

    If the directory contains exactly one .npy file, load and return it as an
    ndarray of shape (N, H, W) — each slice is one depth frame.
    Otherwise return a naturally-sorted list of image Paths.
    """
    d = Path(directory)
    npy_files = [f for f in d.iterdir() if f.suffix.lower() == ".npy"]
    if len(npy_files) == 1:
        return np.load(str(npy_files[0]),allow_pickle=True)
    files = [f for f in d.iterdir() if f.suffix.lower() in extensions]
    return sorted(files, key=_natural_sort_key)


def resolve_intrinsics(cfg):
    """Merge camera preset with per-field overrides; raise if anything is missing."""
    preset = CAMERA_PRESETS.get(cfg.camera, {})
    intr = {}
    for key in ("fx", "fy", "cx", "cy"):
        override = cfg.intrinsics.get(key)
        intr[key] = float(override) if override is not None else preset.get(key)
        if intr[key] is None:
            raise ValueError(
                f"Intrinsic '{key}' not set. Provide it in config "
                f"or choose a known camera (rsD405 | rsD435 | orbbec)."
            )
    depth_scale = cfg.depth_scale
    if depth_scale is None:
        depth_scale = preset.get("default_depth_scale", 1e-3)
    return intr, float(depth_scale)


def depth_to_pcd(depth: np.ndarray, mask: np.ndarray,
                 intrinsics: dict, depth_scale: float, min_points: int):
    """Back-project masked depth to an Open3D PointCloud in camera frame.

    Returns (pcd, centroid) or (None, None) if too few valid points.
    """
    if mask.ndim == 3:
        mask = mask[..., 0]
    valid = (mask > 0) & (depth > 0)

    vs, us = np.where(valid)
    if len(vs) < min_points:
        return None, None

    z = depth[vs, us].astype(np.float64) * depth_scale
    x = (us - intrinsics["cx"]) * z / intrinsics["fx"]
    y = (vs - intrinsics["cy"]) * z / intrinsics["fy"]

    pts = np.stack([x, y, z], axis=1)
    centroid = pts.mean(axis=0)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    return pcd, centroid


def load_mesh_as_pcd(mesh_path: str, num_samples: int, scale: float):
    """Sample points from mesh, scale, and centre at origin.

    Returns (centred_pcd, original_centroid_in_mesh_frame).
    """
    mesh = trimesh.load(str(mesh_path), force="mesh")
    pts = mesh.sample(num_samples).astype(np.float64) * scale

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)

    centroid = np.asarray(pcd.points).mean(axis=0)
    pcd.translate(-centroid)
    return pcd, centroid


def run_icp(cad_pcd_centred: o3d.geometry.PointCloud,
            obs_pcd_camera: o3d.geometry.PointCloud,
            centroid_camera: np.ndarray,
            cfg_icp):
    """Align centred CAD to observation; return (T_camera_from_cad, fitness).

    Steps:
      1. Centre observation at origin (same as centred CAD).
      2. ICP: cad_centred → obs_centred  →  R_icp
      3. T_camera_from_cad = [R_icp | centroid_camera]
    """
    obs_centred = o3d.geometry.PointCloud(obs_pcd_camera)
    obs_centred.translate(-obs_centred.get_center())

    vs = cfg_icp.voxel_size_m
    kd = o3d.geometry.KDTreeSearchParamHybrid(
        radius=cfg_icp.normal_radius_m, max_nn=cfg_icp.normal_max_nn
    )

    cad_down = cad_pcd_centred.voxel_down_sample(vs)
    obs_down = obs_centred.voxel_down_sample(vs)
    cad_down.estimate_normals(search_param=kd)
    obs_down.estimate_normals(search_param=kd)

    reg = o3d.pipelines.registration.registration_icp(
        cad_down, obs_down,
        max_correspondence_distance=cfg_icp.max_corr_dist_m,
        init=np.eye(4),
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        criteria=o3d.pipelines.registration.ICPConvergenceCriteria(
            max_iteration=cfg_icp.max_iterations,
            relative_fitness=cfg_icp.relative_fitness,
            relative_rmse=cfg_icp.relative_rmse,
        ),
    )

    R_icp = reg.transformation[:3, :3]

    T_camera_from_cad = np.eye(4)
    T_camera_from_cad[:3, :3] = R_icp
    T_camera_from_cad[:3, 3] = centroid_camera

    return T_camera_from_cad, reg.fitness, reg.inlier_rmse


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_pipeline(cfg):
    # --- resolve intrinsics ---
    intrinsics, depth_scale = resolve_intrinsics(cfg)
    print(f"Intrinsics: {intrinsics}")
    print(f"Depth scale: {depth_scale}")

    # --- optional extrinsics ---
    cam2robot = None
    if cfg.cam2robot_path is not None:
        cam2robot = np.load(cfg.cam2robot_path)
        assert cam2robot.shape == (4, 4), "cam2robot must be 4×4."
        print(f"Loaded cam2robot from {cfg.cam2robot_path}")

    # --- file lists ---
    depth_source = load_image_folder(cfg.depth_dir)  # ndarray (N,H,W) or list of Paths
    mask_files   = load_image_folder(cfg.mask_dir)

    # --- match depth and mask files by numeric index ---
    depth_is_array = isinstance(depth_source, np.ndarray)
    mask_idx_map = {_get_file_index(f): f for f in mask_files}

    if depth_is_array:
        n_depth = len(depth_source)
        first_mask_idx, last_mask_idx = min(mask_idx_map), max(mask_idx_map)
        print(f"Depth array indices : 0 – {n_depth - 1}")
        print(f"Mask file indices   : {first_mask_idx} – {last_mask_idx}")
        common_indices = sorted(i for i in range(n_depth) if i in mask_idx_map)
        paired = [(i, mask_idx_map[i], i) for i in common_indices]
    else:
        depth_idx_map = {_get_file_index(f): f for f in depth_source}
        first_depth_idx, last_depth_idx = min(depth_idx_map), max(depth_idx_map)
        first_mask_idx, last_mask_idx   = min(mask_idx_map),  max(mask_idx_map)
        print(f"Depth file indices  : {first_depth_idx} – {last_depth_idx}")
        print(f"Mask file indices   : {first_mask_idx} – {last_mask_idx}")
        common_indices = sorted(set(depth_idx_map) & set(mask_idx_map))
        paired = [(depth_idx_map[i], mask_idx_map[i], i) for i in common_indices]
        n_dropped_d = len(depth_source) - len(paired)
        n_dropped_m = len(mask_files)   - len(paired)
        if n_dropped_d:
            print(f"  Dropped {n_dropped_d} depth file(s) with no matching mask.")
        if n_dropped_m:
            print(f"  Dropped {n_dropped_m} mask file(s) with no matching depth.")

    print(f"Matched {len(paired)} depth/mask pairs.")

    # --- mesh scale ---
    mesh_scale = float(cfg.mesh.scale)
    if cfg.mesh.scale_path is not None:
        sp = Path(cfg.mesh.scale_path)
        if sp.suffix.lower() == ".npy":
            mesh_scale = float(np.load(str(sp)))
        elif sp.suffix.lower() == ".npz":
            mesh_scale = np.load(str(sp),allow_pickle=True)["scale"].astype(float)
        elif sp.suffix.lower() == ".json":
            import json
            with open(sp) as fh:
                mesh_scale = float(json.load(fh)["scale"])
        else:
            raise ValueError(f"Unsupported scale file format: {sp.suffix}")
        print(f"Loaded mesh scale from {sp}: {mesh_scale}")

    # --- mesh ---
    print(f"Loading mesh: {cfg.mesh_path}")
    cad_pcd, cad_centroid = load_mesh_as_pcd(
        cfg.mesh_path, cfg.mesh.samples, mesh_scale
    )
    print(f"  {len(cad_pcd.points)} sample points, "
          f"centroid (before centering): {np.round(cad_centroid, 4)}")

    # --- ICP loop ---
    T_camera_list, T_robot_list = [], []
    centroid_list, fitness_list, frame_idx_list, rmse_list = [], [], [], []

    for depth_ref, mf, file_idx in tqdm(paired, total=len(paired), desc="ICP"):
        if depth_is_array:
            depth = depth_source[depth_ref]
        else:
            depth = cv2.imread(str(depth_ref), cv2.IMREAD_UNCHANGED)
            if depth is None:
                print(f"  [WARN] Cannot read depth: {depth_ref}")
                continue
        mask = cv2.imread(str(mf), cv2.IMREAD_UNCHANGED)

        if mask is None:
            print(f"  [WARN] Cannot read mask: {mf}")
            continue

        obs_pcd, centroid = depth_to_pcd(
            depth, mask, intrinsics, depth_scale, cfg.min_valid_points
        )
        if obs_pcd is None:
            print(f"  [WARN] Frame {file_idx}: too few valid points, skipping.")
            continue

        T_cam, fitness, rmse = run_icp(cad_pcd, obs_pcd, centroid, cfg.icp)

        T_camera_list.append(T_cam)
        centroid_list.append(centroid)
        fitness_list.append(fitness)
        rmse_list.append(rmse)
        frame_idx_list.append(file_idx)

        if cam2robot is not None:
            T_robot_list.append(cam2robot @ T_cam)

    # --- save ---
    out = Path(cfg.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    save_dict = {
        "T_camera_from_cad":          np.array(T_camera_list),
        "centroid_in_camera":         np.array(centroid_list),
        "icp_fitness":                np.array(fitness_list),
        "icp_rmse":                     np.array(rmse_list),
        "frame_idx":                  np.array(frame_idx_list),
        "mesh_path":                  str(cfg.mesh_path),
        "cad_centroid_in_mesh_frame": cad_centroid,
    }

    if cam2robot is not None:
        save_dict["T_robot_from_cad"] = np.array(T_robot_list)
        save_dict["cam2robot"]        = cam2robot

    np.savez(out, **save_dict)

    fitness_arr = np.array(fitness_list)
    print(f"\nSaved {len(T_camera_list)} poses → {out}")
    print(f"  Avg ICP fitness: {fitness_arr.mean():.4f}  "
          f"(min {fitness_arr.min():.4f}, max {fitness_arr.max():.4f})")

    # Save resolved config for reproducibility
    OmegaConf.save(cfg, out.with_suffix(".config.yaml"))


if __name__ == "__main__":
    # Accept: --config path/to/cfg.yaml  and/or dotted key=value overrides
    import argparse
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", default=None)
    args, overrides = parser.parse_known_args()

    base_cfg_path = Path(__file__).parent / "conf" / "offline_icp_pose_tracking.yaml"
    cfg = OmegaConf.load(str(base_cfg_path))

    if args.config is not None:
        cfg = OmegaConf.merge(cfg, OmegaConf.load(args.config))

    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))

    print(OmegaConf.to_yaml(cfg))
    run_pipeline(cfg)
