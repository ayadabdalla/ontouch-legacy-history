from __future__ import annotations
import numpy as np
import open3d as o3d
import logging

# Configure logger
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.WARNING)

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
