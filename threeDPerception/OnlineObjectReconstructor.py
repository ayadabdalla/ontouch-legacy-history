import time
import logging
from typing import Any, Dict, Optional, Tuple

import numpy as np
import open3d as o3d

from threeDPerception.OnlinePoseTracker import (
    OnlinePoseTracker,
    SingleObjectPoseTracker,
    STABLE_CONFIG,
)
from threeDPerception.Onlineo3d_viewer import ContinuousO3DViewer
from threeDPerception.utils import depth_color_mask_to_rgbd, twodpixels_to_pcd_indices

logger = logging.getLogger(__name__)
logger.disabled = False

# Display all logger levels
logger.setLevel(logging.INFO)
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)
logger.addHandler(console_handler)


class OnlineObjectReconstructor:
    """
    Minimal RGB-D → pose reconstructor.

    - Builds an RGBD image and point cloud.
    - Transforms to robot frame.
    - (Optionally) seeds registration with 2D pixel correspondences.
    - Updates the 3D object pose tracker.
    - (Optionally) updates a 3D object viewer.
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
            self.tracker: OnlinePoseTracker = SingleObjectPoseTracker(gt_geom, **cfg)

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
        """Check if we should skip update due to rate limiting."""
        if force_update: #overide rate limiting if forced
            return False
        now = time.time()
        if self._last_update_t == 0.0:
            return False
        return (now - self._last_update_t) < self.min_update_interval

    def _valid2dDpts_from_obskeypixels(self, obspixs, img_w, img_h):
        """
        obspixs: (N, 2) either dtype=object with None for invisible,
            or float with NaN for invisible.
        Returns: pts2d (M, 2) int32 in-bounds pixels, and a boolean mask (N,) selecting the kept points.
        """

        if obspixs is None:
            return None, None

        if obspixs.dtype == object:
            # Keep only non-None rows
            keep = np.array([p is not None and p[0] is not None and p[1] is not None for p in obspixs], dtype=bool)
            if not np.any(keep):
                return None, None
            xy = np.array([obspixs[i] for i in np.where(keep)[0]], dtype=np.float32)  # (M, 2)
        else:
            # numeric with NaNs
            keep = ~np.isnan(obspixs).any(axis=1)
            if not np.any(keep):
                return None, None
            xy = obspixs[keep].astype(np.float32)  # (M, 2)

        # round to nearest pixel and clip to image bounds
        xy = np.rint(xy).astype(np.int32)
        x, y = xy[:, 0], xy[:, 1]
        in_bounds = (x >= 0) & (x < img_w) & (y >= 0) & (y < img_h)

        if not np.any(in_bounds):
            return None, None

        pts2d = xy[in_bounds]
        # mask over original N, only those kept and in-bounds
        final_mask = np.zeros((obspixs.shape[0],), dtype=bool)
        final_mask[np.where(keep)[0][in_bounds]] = True
        return pts2d, final_mask

    # -------------------------- getters and setters ----------------------------

    def get_pose(self) -> np.ndarray:
        """Return current 4x4 pose (copy)."""
        return self.tracker.current_pose.copy()

    def get_camera_name(self) -> str:
        """Return the name of the active camera."""
        return self.tracker.camera_name

    def get_trajectory(self) -> np.ndarray:
        """Return Nx4x4 trajectory (at least identity)."""
        traj = self.tracker.trajectory
        if not traj:
            return np.expand_dims(np.eye(4, dtype=np.float32), axis=0)
        return np.stack(traj).astype(np.float32)
    
    def set_reference_indices(self, ref_idx: np.ndarray | None) -> None:
        """Set/clear manually picked target indices (order must match your observation points)."""
        self.manual_ref_indices = None if ref_idx is None else np.asarray(ref_idx, dtype=np.int32).reshape(-1)

    # ------------------------------ API ------------------------------------

    def update(
        self,
        color: np.ndarray,
        depth: np.ndarray,
        mask: Optional[np.ndarray] = None,
        object_observation_keypoints: Optional[np.ndarray] = None,  # pixels (u,v) as Nx2 int array from observed image
        *,
        depth_scale: float = 1000.0,
        depth_trunc: float = 3.0,
        force_update: bool = True,
        camera_name: str = "unknown"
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
            "camera": camera_name,
        }

        # Throttle if needed
        if self._rate_limited(force_update):
            pose = np.eye(4, dtype=np.float32)
            dt = max(t0 - self._last_update_t, 1e-6)
            metrics["frame_rate"] = 1.0 / dt
            return pose, metrics

        # Validate input
        if not self._valid_rgbd_shapes(color, depth, mask):
            logger.warning("Invalid input shapes.")
            return np.eye(4, dtype=np.float32), metrics

        # Require some valid depth
        if (depth > 0).sum() < 0.1 * depth.size:
            logger.warning("Too little valid depth.")
            return np.eye(4, dtype=np.float32), metrics

        try:
            # Build RGBD and point cloud in camera frame
            rgbd = depth_color_mask_to_rgbd(
                color, depth, mask, depth_scale=depth_scale, depth_trunc=depth_trunc
            )
            if rgbd is None:
                logger.warning("Failed to create RGBD image.")
                return np.eye(4, dtype=np.float32), metrics
            pcd_cam = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd, self.intr)
            if len(pcd_cam.points) == 0:
                logger.warning("Empty point cloud.")
                return np.eye(4, dtype=np.float32), metrics
            # Transform to robot/world frame
            # pcd_robot = pcd_cam.transform(self.cam2robot)
            pcd_robot = pcd_cam  #:TODO capturing the frame in terms of camera frame(raw_pose) rather than converting it into robot base transformation
            metrics["point_count"] = len(pcd_robot.points)

            # Optional manual correspondences builder by pixel → 3D seeding
            if object_observation_keypoints is not None and len(object_observation_keypoints) > 0:
                    # if observation_keypoints is not numpy array, convert
                    if not isinstance(object_observation_keypoints, np.ndarray):
                        object_observation_keypoints = np.array(object_observation_keypoints)
                    pts2d, valid_mask = self._valid2dDpts_from_obskeypixels(object_observation_keypoints, img_w=depth.shape[1], img_h=depth.shape[0])
                    indices, pts_robot, valid, _ = twodpixels_to_pcd_indices(
                        pts2d,
                        depth=depth, mask=mask, intr=self.intr, cam2robot=self.cam2robot,
                        pcd_robot=pcd_robot, depth_scale=depth_scale, depth_trunc=depth_trunc,
                        radius=0.01,
                    )
                    good = (indices >= 0) & valid
                    if np.any(good):
                        src_idx = indices[good].astype(np.int32)
                        print("Found", src_idx.shape[0], "valid seeding correspondences.")
                        # --- NEW: use manually-picked target indices if available ---
                        if self.manual_ref_indices is not None and self.manual_ref_indices.shape[0] == indices.shape[0]:
                            manual_refs_M = self.manual_ref_indices[valid_mask]
                            ref_idx_good = manual_refs_M[good]
                            if ref_idx_good.shape[0] == src_idx.shape[0]:
                                raw_corres = np.stack([src_idx, ref_idx_good], axis=1)
                                logger.info("Using manually-picked reference indices.")
                                print("Using manually-picked reference indices.")
                            else:
                                # fallback to trivial mapping if filtering changed counts
                                raw_corres = np.stack([src_idx, np.arange(src_idx.size, dtype=np.int32)], axis=1)
                                print("Warning: manual reference indices count mismatch after filtering; using trivial fallback.")
                        else:
                            # trivial fallback
                            raw_corres = np.stack([src_idx, np.arange(src_idx.size, dtype=np.int32)], axis=1)
                            print("Using trivial fallback for reference indices.")
            else:
                raw_corres = None

            # Track
            pose, source, target, tracker_metrics = self.tracker.update(pcd_robot, raw_corres,camera_name=camera_name)  
            print(pose)

            # Merge tracker-provided metrics if present
            if isinstance(tracker_metrics, dict):
                metrics.update({k: v for k, v in tracker_metrics.items() if k in ("fitness", "rmse")})

            # Viewer (optional)
            if self.viewer is not None and metrics["fitness"] > STABLE_CONFIG["min_fitness"] and metrics["rmse"] < STABLE_CONFIG["max_rmse_multiplier"] * STABLE_CONFIG["icp_threshold"]:
                print(f"fitness: {metrics['fitness']}, rmse: {metrics['rmse']}", camera_name)
                try:
                    # Initialize reference only once when target is first available
                    if (hasattr(self.viewer, "init_reference") and 
                        target is not None and 
                        hasattr(self.viewer, '_ref_initialized')):
                        self.viewer.init_reference(target)
                        self.viewer._ref_initialized = True
                    
                    # Initialize observation only once when source is first available
                    if (hasattr(self.viewer, "init_observation") and 
                        source is not None and 
                        hasattr(self.viewer, '_obs_initialized')):
                        self.viewer.init_observation(source)
                        self.viewer._obs_initialized = True
                    
                    # Update reference pose (only if initialized)
                    if (hasattr(self.viewer, "update_reference") and 
                        hasattr(self.viewer, '_ref_initialized')):
                        self.viewer.update_reference(pose)
                    
                    # Update observation data (only if initialized)
                    if (hasattr(self.viewer, "update_observation") and 
                        source is not None and 
                        hasattr(self.viewer, '_obs_initialized')):
                        self.viewer.update_observation(source)
                        
                except Exception as e:
                    logger.warning(f"Viewer update failed: {e}")
            else:
                if self.viewer is not None:
                    print("Viewer skipped due to low fitness or missing data.", metrics['point_count'],metrics['fitness'], metrics['rmse'], camera_name)

            metrics["success"] = True

        except Exception as e:
            print("update exception:", e)
            logger.error(f"Update failed: {e}")
            pose = self.get_pose()
            metrics["success"] = False

        # Timing
        t1 = time.time()
        metrics["processing_time"] = t1 - t0
        if self._last_update_t > 0:
            dt = max(t1 - self._last_update_t, 1e-6)
            metrics["frame_rate"] = 1.0 / dt

        self._last_update_t = t1
        return pose, metrics

    def reset(self) -> None:
        """Reset tracker and timing."""
        self.tracker.reset()
        self._last_update_t = 0.0