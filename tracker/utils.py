from __future__ import annotations
import numpy as np
import open3d as o3d
import logging

# Configure logger
logger = logging.getLogger(__name__)
logging.disable(logging.CRITICAL)

###############################################################################
#                           Helper utilities                                 #
###############################################################################

def make_o3d_intrinsics(
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    width: int,
    height: int,
) -> o3d.camera.PinholeCameraIntrinsic:
    """Construct an Open3D pinhole‑camera intrinsic."""
    intr = o3d.camera.PinholeCameraIntrinsic()
    intr.set_intrinsics(width, height, fx, fy, cx, cy)
    return intr


def depth_color_mask_to_rgbd(
    color: np.ndarray,
    depth: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    depth_scale: float = 1000.0,
    depth_trunc: float = 3.0,
) -> o3d.geometry.RGBDImage:
    """Convert masked RGB‑D NumPy arrays → Open3D RGBDImage."""
    if mask is not None:
        depth = np.where(mask, depth, 0)
        color = np.where(mask[..., None], color, 0)
    else:
        logger.warning("No mask provided, will not 3D reconstruct.")
        return None
    depth_o3d = (
        o3d.geometry.Image(depth.astype(np.uint16))
        if depth.dtype != np.float32
        else o3d.geometry.Image(depth.copy())
    )
    color_o3d = o3d.geometry.Image(color.astype(np.uint8, order='c'))
    return o3d.geometry.RGBDImage.create_from_color_and_depth(
        color_o3d,
        depth_o3d,
        depth_scale=depth_scale,
        depth_trunc=depth_trunc,
        convert_rgb_to_intensity=False,
    )


def twodpixels_to_pcd_indices(
    correspondences,                # Iterable[(x, y)]
    depth,                          # HxW, uint16 (in depth_scale units) or float32 meters
    mask,                           # HxW, bool (used to mirror masked PCD)
    intr: o3d.camera.PinholeCameraIntrinsic,
    cam2robot: np.ndarray,          # 4x4 robot_T_cam, same you used for pcd_cam.transform(...)
    pcd_robot: o3d.geometry.PointCloud,
    *,
    depth_scale: float = 1000.0,
    depth_trunc: float = 3.0,
    radius: float | None = None     # meters; if set, only accept matches within this radius
):
    """
    Map 2D pixels to indices in an existing point cloud (robot frame).
    """
    H, W = depth.shape[:2]
    fx, fy = intr.get_focal_length()
    cx, cy = intr.get_principal_point()

    coords = np.asarray(correspondences, dtype=np.int64).squeeze()
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError("correspondences must be iterable of (x, y)")

    xs, ys = coords[:, 0], coords[:, 1]
    inside = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H) # inside image bounds

    # Depth meters
    z_raw = np.zeros(xs.shape, dtype=np.float32)
    z_raw[inside] = depth[ys[inside], xs[inside]].astype(np.float32)
    Zm = z_raw / float(depth_scale) # convert the depth to meters

    if mask is None:
        in_mask = np.ones_like(inside, dtype=bool) # inside the masked object
    else:
        in_mask = np.zeros_like(inside, dtype=bool)
        in_mask[inside] = mask[ys[inside], xs[inside]] # apply mask on pixels inside the image bounds

    has_depth = Zm > 0
    within_trunc = Zm <= float(depth_trunc) if depth_trunc is not None else np.ones_like(Zm, bool)
    valid = inside & in_mask & has_depth & within_trunc

    # Back-project to camera frame
    X = np.full(xs.shape, np.nan, dtype=np.float32)
    Y = np.full(xs.shape, np.nan, dtype=np.float32)
    Z = np.full(xs.shape, np.nan, dtype=np.float32)
    xv = xs[valid].astype(np.float32)
    yv = ys[valid].astype(np.float32)
    Zv = Zm[valid]
    X[valid] = (xv - cx) / fx * Zv
    Y[valid] = (yv - cy) / fy * Zv
    Z[valid] = Zv
    pts_cam = np.stack([X, Y, Z], axis=1)  # (N,3)

    # Camera -> robot
    pts_robot = np.full_like(pts_cam, np.nan, dtype=np.float32)
    if np.any(valid):
        T = cam2robot
        if T.shape != (4, 4):
            raise ValueError("cam2robot must be 4x4 (robot_T_cam)")
        hv = np.concatenate([pts_cam[valid], np.ones((valid.sum(), 1), dtype=np.float32)], axis=1)
        rv = (T @ hv.T).T[:, :3]
        pts_robot[valid] = rv

    # KD-tree over your built point cloud
    idxs = np.full((coords.shape[0],), -1, dtype=np.int64)
    dists = np.full((coords.shape[0],), np.inf, dtype=np.float64)

    if len(pcd_robot.points) > 0:
        kdt = o3d.geometry.KDTreeFlann(pcd_robot)
        for i, ok in enumerate(valid):
            if not ok:
                continue
            q = pts_robot[i].astype(np.float64)
            if not np.all(np.isfinite(q)):
                continue

            if radius is None:
                k, ind, d2 = kdt.search_knn_vector_3d(q, 1)
                if k > 0:
                    idxs[i] = ind[0]
                    dists[i] = d2[0]
            else:
                k, ind, d2 = kdt.search_radius_vector_3d(q, float(radius))
                if k > 0:
                    j = int(np.argmin(d2))
                    idxs[i] = ind[j]
                    dists[i] = d2[j]

    return idxs, pts_robot, valid, dists
