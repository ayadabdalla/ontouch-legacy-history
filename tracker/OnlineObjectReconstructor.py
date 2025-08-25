import time
import logging
from typing import Any, Dict, Optional, Tuple

import numpy as np
import open3d as o3d

from tracker.OnlinePoseTracker import (
    OnlinePoseTracker,
    StaticTargetPoseTracker,
    STABLE_CONFIG,
)
from tracker.Onlineo3d_viewer import ContinuousO3DViewer
from tracker.utils import correspondences_to_pcd_indices, depth_color_mask_to_rgbd

logger = logging.getLogger(__name__)
# logger.disabled = True


class OnlineObjectReconstructor:
    """
    Minimal RGB-D → pose reconstructor.

    - Builds an RGBD image and point cloud.
    - Transforms to robot frame.
    - (Optionally) seeds registration with 2D pixel correspondences.
    - Updates the pose tracker.
    - (Optionally) updates a viewer.
    """

    def __init__(
        self,
        intrinsics: o3d.camera.PinholeCameraIntrinsic,
        cam2robot: np.ndarray,
        *,
        gt_geom: Optional[o3d.geometry.Geometry] = None,
        pose_tracker_kwargs: Optional[Dict[str, Any]] = None,
        viewer: Optional[ContinuousO3DViewer] = None,
        min_update_interval: float = 0.033,  # ~30 FPS cap
    ) -> None:
        if cam2robot.shape != (4, 4):
            raise ValueError("cam2robot must be 4x4")

        self.intr = intrinsics
        self.cam2robot = cam2robot
        self.viewer = viewer
        self.min_update_interval = float(min_update_interval)
        self.manual_ref_indices: Optional[np.ndarray] = None  # <— NEW


        self._last_update_t = 0.0

        cfg = dict(STABLE_CONFIG)
        if pose_tracker_kwargs:
            cfg.update(pose_tracker_kwargs)

        if gt_geom is not None:
            self.tracker: OnlinePoseTracker = StaticTargetPoseTracker(gt_geom, **cfg)
        else:
            self.tracker = OnlinePoseTracker(**cfg)

    # ----------------------------- helpers ---------------------------------

    @staticmethod
    def _valid_rgbd_shapes(color: np.ndarray, depth: np.ndarray, mask: Optional[np.ndarray]) -> bool:
        if color.ndim != 3 or depth.ndim != 2:
            return False
        if color.shape[:2] != depth.shape:
            return False
        if mask is not None and mask.shape != depth.shape:
            return False
        return True

    def _rate_limited(self, force_update: bool) -> bool:
        if force_update:
            return False
        now = time.time()
        if self._last_update_t == 0.0:
            return False
        return (now - self._last_update_t) < self.min_update_interval

    # ------------------------------ API ------------------------------------

    def set_reference_indices(self, ref_idx: np.ndarray | None) -> None:
        """Set/clear manually picked target indices (order must match your observation points)."""
        self.manual_ref_indices = None if ref_idx is None else np.asarray(ref_idx, dtype=np.int32).reshape(-1)

    def update(
        self,
        color: np.ndarray,
        depth: np.ndarray,
        mask: Optional[np.ndarray] = None,
        point_correspondences: Optional[np.ndarray] = None,  # pixels (u,v) as Nx2 int array
        *,
        depth_scale: float = 1000.0,
        depth_trunc: float = 3.0,
        force_update: bool = False,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Run one update step.

        Returns:
            pose (4x4 float32), quality metrics dict
        """
        t0 = time.time()

        metrics: Dict[str, Any] = {
            "success": False,
            "fitness": 0.0,
            "rmse": float("inf"),
            "processing_time": 0.0,
            "frame_rate": 0.0,
            "point_count": 0,
        }

        # Throttle if needed
        if self._rate_limited(force_update):
            pose = self.get_pose()
            dt = max(t0 - self._last_update_t, 1e-6)
            metrics["frame_rate"] = 1.0 / dt
            return pose, metrics

        # Validate input
        if not self._valid_rgbd_shapes(color, depth, mask):
            logger.warning("Invalid input shapes.")
            return self.get_pose(), metrics

        # Require some valid depth
        if (depth > 0).sum() < 0.1 * depth.size:
            logger.warning("Too little valid depth.")
            return self.get_pose(), metrics

        try:
            # Build RGBD and point cloud in camera frame
            rgbd = depth_color_mask_to_rgbd(
                color, depth, mask, depth_scale=depth_scale, depth_trunc=depth_trunc
            )
            if rgbd is None:
                logger.warning("Failed to create RGBD image.")
                return self.get_pose(), metrics

            pcd_cam = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd, self.intr)
            if len(pcd_cam.points) == 0:
                logger.warning("Empty point cloud.")
                return self.get_pose(), metrics

            # Transform to robot/world frame
            pcd_robot = pcd_cam.transform(self.cam2robot)
            metrics["point_count"] = len(pcd_robot.points)

            # Optional pixel → 3D seeding
            raw_corres = None
            if point_correspondences is not None and len(point_correspondences) > 0:
                    point_correspondences = point_correspondences.cpu().numpy()
                    point_correspondences = point_correspondences[:,-1,:,:]
                    pts2d = np.asarray(point_correspondences, dtype=np.int32).reshape(-1, 2)


                    indices, pts_robot, valid, _ = correspondences_to_pcd_indices(
                        pts2d,
                        depth=depth, mask=mask, intr=self.intr, cam2robot=self.cam2robot,
                        pcd_robot=pcd_robot, depth_scale=depth_scale, depth_trunc=depth_trunc,
                        radius=0.01,
                    )
                    good = (indices >= 0) & valid
                    if np.any(good):
                        src_idx = indices[good].astype(np.int32)

                        # --- NEW: use manually-picked target indices if available ---
                        if self.manual_ref_indices is not None and self.manual_ref_indices.shape[0] == indices.shape[0]:
                            ref_idx_good = self.manual_ref_indices[good]
                            if ref_idx_good.shape[0] == src_idx.shape[0]:
                                raw_corres = np.stack([src_idx, ref_idx_good], axis=1)
                                # raw_corres = np.stack([ref_idx_good,src_idx], axis=1)
                            else:
                                # fallback to trivial mapping if filtering changed counts
                                raw_corres = np.stack([src_idx, np.arange(src_idx.size, dtype=np.int32)], axis=1)
                        else:
                            # trivial fallback
                            raw_corres = np.stack([src_idx, np.arange(src_idx.size, dtype=np.int32)], axis=1)

            # Track
            pose, source, target, tracker_metrics = self.tracker.update(pcd_robot, raw_corres)

            # Merge tracker-provided metrics if present
            if isinstance(tracker_metrics, dict):
                metrics.update({k: v for k, v in tracker_metrics.items() if k in ("fitness", "rmse")})

            # Viewer (optional)
            if self.viewer is not None:
                try:
                    if getattr(self.viewer, "init_reference", None) and target is not None:
                        # one-time init inside the viewer is expected
                        self.viewer.init_reference(target)
                    if getattr(self.viewer, "init_observation", None) and source is not None:
                        self.viewer.init_observation(source)
                    if getattr(self.viewer, "update_reference", None):
                        self.viewer.update_reference(pose)
                    if getattr(self.viewer, "update_observation", None) and source is not None:
                        self.viewer.update_observation(source)
                except Exception as e:
                    logger.warning(f"Viewer update failed: {e}")

            metrics["success"] = True

        except Exception as e:
            logger.error(f"Update failed: {e}")
            pose = self.get_pose()

        # Timing
        t1 = time.time()
        metrics["processing_time"] = t1 - t0
        if self._last_update_t > 0:
            dt = max(t1 - self._last_update_t, 1e-6)
            metrics["frame_rate"] = 1.0 / dt

        self._last_update_t = t1
        return pose, metrics

    # -------------------------- small utilities ----------------------------

    def get_pose(self) -> np.ndarray:
        """Return current 4x4 pose (copy)."""
        return self.tracker.current_pose.copy()

    def get_trajectory(self) -> np.ndarray:
        """Return Nx4x4 trajectory (at least identity)."""
        traj = self.tracker.trajectory
        if not traj:
            return np.expand_dims(np.eye(4, dtype=np.float32), axis=0)
        return np.stack(traj).astype(np.float32)

    def reset(self) -> None:
        """Reset tracker and timing."""
        self.tracker.reset()
        self._last_update_t = 0.0