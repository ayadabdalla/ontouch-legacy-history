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


from typing import Optional
logger = logging.getLogger(__name__)

def depth_color_mask_to_rgbd(
    color: np.ndarray,
    depth: np.ndarray,
    mask: Optional[np.ndarray] = None,
    *,
    depth_scale: float = 1000.0,
    depth_trunc: float = 3.0,
) -> Optional[o3d.geometry.RGBDImage]:
    """
    Convert masked RGB-D NumPy arrays → Open3D RGBDImage.

    Args:
        color: HxWx3 uint8 (preferred) or float in [0,255]/[0,1]; will be cast to uint8.
        depth: HxW float32 meters or uint16 depth units (e.g., millimeters). If float,
               values are assumed to be meters.
        mask:  HxW boolean or uint8/uint16 mask (nonzero=keep).
        depth_scale: If depth is uint16, this is units-per-meter (e.g., 1000 for mm).
        depth_trunc: Truncate depths beyond this (in meters).

    Returns:
        Open3D RGBDImage, or None if no usable mask/pixels.
    """
    # --- Basic validation ---
    if color.ndim != 3 or color.shape[2] != 3:
        raise ValueError(f"color must be HxWx3, got shape {color.shape}")
    if depth.ndim != 2:
        raise ValueError(f"depth must be HxW, got shape {depth.shape}")
    if color.shape[:2] != depth.shape:
        raise ValueError("color and depth spatial dims must match")

    H, W = depth.shape

    # --- Handle mask ---
    if mask is None:
        logger.warning("No mask provided, will not 3D reconstruct.")
        return None
    if mask.shape != depth.shape:
        raise ValueError("mask must be HxW matching depth")

    # Normalize mask to boolean
    mask_bool = mask.astype(bool)

    # Erode the mask once to shave noisy borders (3x3, one iteration).
    # Implement morphology min-filter via block shifts (no scipy/cv2 dependency).
    def erode1(m: np.ndarray) -> np.ndarray:
        # 3x3 erosion = logical AND of all 3x3 neighbors
        er = m.copy()
        # Pad with False to avoid wrap-around
        padded = np.pad(m, 1, mode="constant", constant_values=False)
        # AND across the 3x3 neighborhood
        er = (
            padded[0:H,   0:W]   & padded[0:H,   1:W+1] & padded[0:H,   2:W+2] &
            padded[1:H+1, 0:W]   & padded[1:H+1, 1:W+1] & padded[1:H+1, 2:W+2] &
            padded[2:H+2, 0:W]   & padded[2:H+2, 1:W+1] & padded[2:H+2, 2:W+2]
        )
        return er

    mask_eroded = erode1(mask_bool)

    # Apply mask to inputs
    color_masked = np.where(mask_eroded[..., None], color, 0)
    depth_masked = np.where(mask_eroded, depth, 0)

    # Early exit if too few pixels remain
    if np.count_nonzero(mask_eroded) < 32:  # heuristic
        logger.warning("Masked region too small; skipping RGB-D creation.")
        return None

    # --- Depth preprocessing: infill small holes & clamp/truncate ---
    # Work in meters as float32 internally
    # if depth_masked.dtype == np.uint16 or depth_masked.dtype == np.uint32:
    depth_m = depth_masked.astype(np.float32) / float(depth_scale)
    # else:
        # depth_m = depth_masked.astype(np.float32)

    # Zero or NaN treated as invalid
    invalid = (depth_m <= 0) | ~np.isfinite(depth_m)

    # Iterative neighbor-average infill for small holes
    # (4-neighborhood; a few passes to close thin gaps)
    def infill_small_holes(d: np.ndarray, invalid_mask: np.ndarray, passes: int = 4) -> np.ndarray:
        d_filled = d.copy()
        inv = invalid_mask.copy()
        for _ in range(passes):
            if not inv.any():
                break
            # Sum of valid neighbors (up/down/left/right)
            sumv = np.zeros_like(d_filled)
            cntv = np.zeros_like(d_filled, dtype=np.uint16)

            # up
            v = d_filled.copy()
            v[1:] = d_filled[:-1]
            m = np.zeros_like(inv, dtype=bool)
            m[1:] = ~inv[:-1]
            sumv[m] += v[m]
            cntv[m] += 1

            # down
            v = d_filled.copy()
            v[:-1] = d_filled[1:]
            m = np.zeros_like(inv, dtype=bool)
            m[:-1] = ~inv[1:]
            sumv[m] += v[m]
            cntv[m] += 1

            # left
            v = d_filled.copy()
            v[:, 1:] = d_filled[:, :-1]
            m = np.zeros_like(inv, dtype=bool)
            m[:, 1:] = ~inv[:, :-1]
            sumv[m] += v[m]
            cntv[m] += 1

            # right
            v = d_filled.copy()
            v[:, :-1] = d_filled[:, 1:]
            m = np.zeros_like(inv, dtype=bool)
            m[:, :-1] = ~inv[:, 1:]
            sumv[m] += v[m]
            cntv[m] += 1

            can_fill = inv & (cntv > 0)
            d_filled[can_fill] = (sumv[can_fill] / cntv[can_fill]).astype(np.float32)
            # Recompute invalid for next pass: keep only those still zero/non-finite
            inv = (d_filled <= 0) | ~np.isfinite(d_filled)
        return d_filled

    depth_m = infill_small_holes(depth_m, invalid, passes=4)

    # Truncate far depths (in meters)
    if depth_trunc is not None and depth_trunc > 0:
        depth_m = np.minimum(depth_m, float(depth_trunc))

    # Replace remaining invalid with 0
    depth_m[~np.isfinite(depth_m)] = 0.0
    depth_m[depth_m < 0] = 0.0

    # --- Convert to Open3D Images ---
    # Color to uint8 contiguous
    if color_masked.dtype != np.uint8:
        if color_masked.dtype.kind in ("f",):
            c = color_masked
            if c.max() <= 1.01:  # likely 0..1
                c = (c * 255.0)
            color_u8 = np.clip(np.rint(c), 0, 255).astype(np.uint8, order="C")
        else:
            color_u8 = np.clip(color_masked, 0, 255).astype(np.uint8, order="C")
    else:
        color_u8 = np.ascontiguousarray(color_masked)

    color_o3d = o3d.geometry.Image(color_u8)

    # Depth: Open3D accepts float32 depth in meters OR uint16 in depth units with depth_scale
    # Keep float32 meters for simplicity/precision
    depth_f32 = depth_m.astype(np.float32, copy=False)
    depth_o3d = o3d.geometry.Image(depth_f32)

    # --- Create RGBDImage ---
    rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
        color_o3d,
        depth_o3d,
        depth_scale=1.0,               # meters already
        depth_trunc=depth_trunc,
        convert_rgb_to_intensity=False,
    )
    return rgbd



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
