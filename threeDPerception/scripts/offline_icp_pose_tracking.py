"""
Offline ICP-based object pose tracking — multi-object, multi-camera.

Skips segmentation — masks must already exist.  For each recording × camera
pair the masked depth is back-projected to a point cloud and aligned to a
CAD/mesh model via ICP, producing a 4×4 pose per frame in camera frame (and
optionally robot frame).

Config is loaded from ../conf/offline_icp_pose_tracking.yaml.

    python offline_icp_pose_tracking.py

Per-recording metadata (metadata/metadata.npy) is read automatically to
obtain:
  * cameras_used            – which cameras to run (unless overridden in cfg)
  * camera_to_robot_extrinsics – cam→robot 4×4 per camera
  * depth_scale             – depth multiplier per camera

Output (NPZ saved to <recording_dir>/<output_subdir>/<camera>_object_pose.npz):
  T_camera_from_cad          (N,4,4)  pose per frame in camera frame
  T_robot_from_cad           (N,4,4)  pose per frame in robot frame  [optional]
  centroid_in_camera         (N,3)    object centroid in camera frame
  icp_fitness                (N,)     ICP fitness score per frame
  icp_rmse                   (N,)     ICP inlier RMSE per frame
  frame_idx                  (N,)     original frame index in the file list
  mesh_path                  str      mesh file used
  cad_centroid_in_mesh_frame (3,)     mesh centroid before centering
  cam2robot                  (4,4)    camera-to-robot extrinsic used  [optional]

A copy of the resolved config is saved alongside each NPZ as <npz>.config.yaml.
"""

import json
import re
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import trimesh
from omegaconf import OmegaConf
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Low-level helpers (unchanged from single-camera version)
# ---------------------------------------------------------------------------

def _natural_sort_key(p: Path):
    return [int(t) if t.isdigit() else t.lower()
            for t in re.split(r"(\d+)", p.name)]


def _get_file_index(p: Path) -> int:
    """Extract the first integer found in the filename stem."""
    m = re.search(r"\d+", p.stem)
    return int(m.group()) if m else -1


def load_image_folder(directory, extensions=(".png", ".jpg", ".tiff", ".tif")):
    """Return depth frames from a directory.

    If the directory contains exactly one .npy file, load it as an ndarray of
    shape (N, H, W).  Otherwise return a naturally-sorted list of image Paths.
    """
    d = Path(directory)
    npy_files = [f for f in d.iterdir() if f.suffix.lower() == ".npy"]
    if len(npy_files) == 1:
        return np.load(str(npy_files[0]), mmap_mode='r')
    files = [f for f in d.iterdir() if f.suffix.lower() in extensions]
    return sorted(files, key=_natural_sort_key)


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
    """Align centred CAD to observation; return (T_camera_from_cad, fitness, rmse)."""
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
# Per-recording metadata helpers
# ---------------------------------------------------------------------------

def load_recording_metadata(recording_dir: Path) -> dict:
    """Load metadata/metadata.npy; return dict (empty if file missing)."""
    meta_path = recording_dir / "metadata" / "metadata.npy"
    if meta_path.exists():
        return np.load(str(meta_path), allow_pickle=True).item()
    return {}


def get_cameras(meta: dict, cfg) -> list:
    """Return the list of camera names to process for this recording."""
    if cfg.cameras is not None:
        return list(cfg.cameras)
    cameras = meta.get("cameras_used", [])
    if not cameras:
        raise ValueError(
            "No cameras found in metadata and cfg.cameras is null. "
            "Set cfg.cameras explicitly."
        )
    return list(cameras)


def get_cam2robot(meta: dict, cam_name: str, cfg) -> np.ndarray | None:
    """Return cam→robot 4×4 or None if unavailable."""
    extrinsics = meta.get("camera_to_robot_extrinsics", {})
    if cam_name in extrinsics:
        T = np.array(extrinsics[cam_name])
        assert T.shape == (4, 4), f"cam2robot for {cam_name} must be 4×4"
        return T

    fallback = OmegaConf.to_container(cfg.get("cam2robot_fallback", {}), resolve=True)
    path = fallback.get(cam_name)
    if path is not None:
        T = np.load(path)
        assert T.shape == (4, 4)
        return T
    return None


def get_depth_scale(meta: dict, cam_name: str, cfg) -> float:
    """Return depth scale (raw_uint16 × scale = metres).

    Priority: depth_scale_override > metadata > depth_scale_fallback.
    """
    override = OmegaConf.to_container(cfg.get("depth_scale_override", {}), resolve=True)
    if cam_name in override and override[cam_name] is not None:
        return float(override[cam_name])

    depth_scales = meta.get("depth_scale", {})
    if cam_name in depth_scales:
        return float(depth_scales[cam_name])

    fallback = OmegaConf.to_container(cfg.get("depth_scale_fallback", {}), resolve=True)
    if cam_name in fallback and fallback[cam_name] is not None:
        return float(fallback[cam_name])

    raise ValueError(
        f"No depth_scale for camera '{cam_name}' in override, metadata, or fallback config."
    )


def get_intrinsics(cam_name: str, cfg) -> dict:
    """Return {fx, fy, cx, cy} from camera_presets."""
    presets = OmegaConf.to_container(cfg.camera_presets, resolve=True)
    preset = presets.get(cam_name, {})
    for k in ("fx", "fy", "cx", "cy"):
        if k not in preset:
            raise ValueError(
                f"Intrinsic '{k}' not found for camera '{cam_name}'. "
                f"Add it to camera_presets in the config."
            )
    return {k: float(preset[k]) for k in ("fx", "fy", "cx", "cy")}


def get_depth_dir(recording_dir: Path, cam_name: str, cfg) -> Path:
    """Return depth data directory for a camera."""
    prefix_map = OmegaConf.to_container(cfg.camera_dir_prefix, resolve=True)
    prefix = prefix_map.get(cam_name, cam_name)
    return recording_dir / f"{prefix}_depth_data"


def get_mask_dir(recording_dir: Path, cam_name: str, cfg, obj_cfg) -> Path:
    """Return mask directory for a camera.

    Tries per-camera sub-directory first; falls back to the root masks dir
    (older recordings with flat mask structure).
    """
    masks_root = recording_dir / obj_cfg.get("masks_subdir", cfg.masks_subdir)
    per_cam = masks_root / cam_name
    if per_cam.is_dir():
        return per_cam
    return masks_root


def get_mesh_path(recording_dir: Path, cfg, obj_cfg) -> Path:
    """Return path to the mesh .obj file."""
    subdir = obj_cfg.get("mesh_subdir", cfg.mesh.subdir)
    return recording_dir / subdir / cfg.mesh.filename


def resolve_mesh_scale(recording_dir: Path, cfg) -> float:
    """Return mesh scale (metres/unit), loading from file if configured."""
    scale = float(cfg.mesh.scale)
    if cfg.mesh.scale_path is not None:
        sp = recording_dir / cfg.mesh.scale_path
        if sp.suffix.lower() == ".npy":
            scale = float(np.load(str(sp)))
        elif sp.suffix.lower() == ".npz":
            scale = float(np.load(str(sp), allow_pickle=True)["scale"])
        elif sp.suffix.lower() == ".json":
            with open(sp) as fh:
                scale = float(json.load(fh)["scale"])
        else:
            raise ValueError(f"Unsupported scale file format: {sp.suffix}")
        print(f"  Loaded mesh scale from {sp}: {scale}")
    return scale


# ---------------------------------------------------------------------------
# Single-camera ICP pipeline
# ---------------------------------------------------------------------------

def run_camera_pipeline(
    recording_dir: Path,
    cam_name: str,
    cad_pcd: o3d.geometry.PointCloud,
    cad_centroid: np.ndarray,
    meta: dict,
    cfg,
    obj_cfg,
):
    """Run the full ICP pipeline for one camera in one recording."""
    print(f"\n  Camera: {cam_name}")

    # --- check for existing output ---
    out = recording_dir / cfg.output_subdir / cfg.output_pattern.format(camera=cam_name)
    if out.exists():
        if cfg.get("skip_existing", True):
            print(f"    [SKIP] output already exists: {out}")
            return
        else:
            print(f"    [WARN] overwriting existing output: {out}")

    intrinsics  = get_intrinsics(cam_name, cfg)
    depth_scale = get_depth_scale(meta, cam_name, cfg)
    cam2robot   = get_cam2robot(meta, cam_name, cfg)
    depth_dir   = get_depth_dir(recording_dir, cam_name, cfg)
    mask_dir    = get_mask_dir(recording_dir, cam_name, cfg, obj_cfg)

    print(f"    depth_dir   : {depth_dir}")
    print(f"    mask_dir    : {mask_dir}")
    print(f"    depth_scale : {depth_scale}")
    print(f"    cam2robot   : {'from metadata' if cam2robot is not None else 'None (camera frame only)'}")
    print(f"    intrinsics  : {intrinsics}")

    if not depth_dir.is_dir():
        print(f"    [SKIP] depth_dir not found: {depth_dir}")
        return
    if not mask_dir.is_dir():
        print(f"    [SKIP] mask_dir not found: {mask_dir}")
        return

    # --- file lists ---
    depth_source = load_image_folder(depth_dir)
    mask_files   = load_image_folder(mask_dir)

    depth_is_array = isinstance(depth_source, np.ndarray)
    mask_idx_map   = {_get_file_index(f): f for f in mask_files}

    if depth_is_array:
        common_indices = sorted(i for i in range(len(depth_source)) if i in mask_idx_map)
        paired = [(i, mask_idx_map[i], i) for i in common_indices]
    else:
        depth_idx_map  = {_get_file_index(f): f for f in depth_source}
        common_indices = sorted(set(depth_idx_map) & set(mask_idx_map))
        paired = [(depth_idx_map[i], mask_idx_map[i], i) for i in common_indices]
        n_d = len(depth_source) - len(paired)
        n_m = len(mask_files)   - len(paired)
        if n_d:
            print(f"    Dropped {n_d} depth file(s) with no matching mask.")
        if n_m:
            print(f"    Dropped {n_m} mask file(s) with no matching depth.")

    print(f"    Matched {len(paired)} depth/mask pairs.")
    if not paired:
        print("    [SKIP] No matched pairs.")
        return

    # --- ICP loop ---
    T_camera_list, T_robot_list = [], []
    centroid_list, fitness_list, rmse_list, frame_idx_list = [], [], [], []

    for depth_ref, mf, file_idx in tqdm(paired, total=len(paired),
                                        desc=f"ICP {cam_name}"):
        if depth_is_array:
            depth = depth_source[depth_ref]
        else:
            depth = cv2.imread(str(depth_ref), cv2.IMREAD_UNCHANGED)
            if depth is None:
                print(f"    [WARN] Cannot read depth: {depth_ref}")
                continue

        mask = cv2.imread(str(mf), cv2.IMREAD_UNCHANGED)
        if mask is None:
            print(f"    [WARN] Cannot read mask: {mf}")
            continue

        obs_pcd, centroid = depth_to_pcd(
            depth, mask, intrinsics, depth_scale, cfg.min_valid_points
        )
        if obs_pcd is None:
            continue

        T_cam, fitness, rmse = run_icp(cad_pcd, obs_pcd, centroid, cfg.icp)

        T_camera_list.append(T_cam)
        centroid_list.append(centroid)
        fitness_list.append(fitness)
        rmse_list.append(rmse)
        frame_idx_list.append(file_idx)

        if cam2robot is not None:
            T_robot_list.append(cam2robot @ T_cam)

    if not T_camera_list:
        print("    [SKIP] No valid frames processed.")
        return

    # --- save ---
    out_dir = recording_dir / cfg.output_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / cfg.output_pattern.format(camera=cam_name)

    save_dict = {
        "T_camera_from_cad":          np.array(T_camera_list),
        "centroid_in_camera":         np.array(centroid_list),
        "icp_fitness":                np.array(fitness_list),
        "icp_rmse":                   np.array(rmse_list),
        "frame_idx":                  np.array(frame_idx_list),
        "mesh_path":                  str(get_mesh_path(recording_dir, cfg, obj_cfg)),
        "cad_centroid_in_mesh_frame": cad_centroid,
    }
    if cam2robot is not None:
        save_dict["T_robot_from_cad"] = np.array(T_robot_list)
        save_dict["cam2robot"]        = cam2robot

    np.savez(str(out), **save_dict)

    fitness_arr = np.array(fitness_list)
    print(f"    Saved {len(T_camera_list)} poses → {out}")
    print(f"    Avg ICP fitness: {fitness_arr.mean():.4f}  "
          f"(min {fitness_arr.min():.4f}, max {fitness_arr.max():.4f})")


# ---------------------------------------------------------------------------
# Discovery helpers
# ---------------------------------------------------------------------------

def discover_recordings(data_root: Path, categories):
    """Yield (instance_name, recording_dir) for every extracted recording found.

    For each category directory the function scans instance subdirectories
    (those that contain at least one extracted_recording_* folder) and yields
    all extracted recording paths within them.

    categories: list of category names, or None to scan all subdirs of data_root.
    """
    if categories is None:
        categories = sorted(d.name for d in data_root.iterdir() if d.is_dir())

    for cat in categories:
        cat_dir = data_root / cat
        if not cat_dir.is_dir():
            print(f"[WARN] Category directory not found: {cat_dir}")
            continue

        for instance_dir in sorted(cat_dir.iterdir()):
            if not instance_dir.is_dir():
                continue
            rec_dirs = sorted(
                d for d in instance_dir.iterdir()
                if d.is_dir() and d.name.startswith("extracted_recording")
            )
            for rec_dir in rec_dirs:
                yield instance_dir.name, rec_dir


# ---------------------------------------------------------------------------
# Main pipeline — loops objects × cameras
# ---------------------------------------------------------------------------

def run_pipeline(cfg):
    data_root = Path(cfg.data_root)
    overrides = OmegaConf.to_container(
        cfg.get("instance_overrides", OmegaConf.create({})), resolve=True
    )

    for instance_name, rec_dir in discover_recordings(data_root, cfg.objects):
        obj_cfg = OmegaConf.create(overrides.get(instance_name, {}))

        print(f"\n{'='*60}")
        print(f"Instance : {instance_name}")
        print(f"Recording: {rec_dir}")

        # --- metadata ---
        meta = load_recording_metadata(rec_dir)
        cameras = get_cameras(meta, cfg)
        print(f"Cameras  : {cameras}")

        # --- mesh (loaded once per recording, shared across cameras) ---
        mesh_path  = get_mesh_path(rec_dir, cfg, obj_cfg)
        mesh_scale = resolve_mesh_scale(rec_dir, cfg)

        if not mesh_path.exists():
            print(f"  [SKIP] mesh not found: {mesh_path}")
            continue

        print(f"  Loading mesh: {mesh_path}")
        cad_pcd, cad_centroid = load_mesh_as_pcd(
            mesh_path, cfg.mesh.samples, mesh_scale
        )
        print(f"  {len(cad_pcd.points)} sample points, "
              f"centroid (before centering): {np.round(cad_centroid, 4)}")

        # --- per-camera ICP ---
        for cam_name in cameras:
            run_camera_pipeline(
                rec_dir, cam_name, cad_pcd, cad_centroid, meta, cfg, obj_cfg
            )

    print(f"\n{'='*60}")
    print("Done.")


if __name__ == "__main__":
    cfg_path = Path(__file__).parent.parent / "conf" / "offline_icp_pose_tracking.yaml"
    cfg = OmegaConf.load(str(cfg_path))
    print(OmegaConf.to_yaml(cfg))
    run_pipeline(cfg)
