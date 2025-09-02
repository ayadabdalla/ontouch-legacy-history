from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple

import logging
import numpy as np
import open3d as o3d

logger = logging.getLogger(__name__)
logger.disabled = False

# Display all logger levels
logger.setLevel(logging.DEBUG)
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.DEBUG)
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)
logger.addHandler(console_handler)

# Minimal, sane defaults
STABLE_CONFIG: Dict[str, Any] = {
    "voxel_size": 0.003,
    "icp_threshold": 0.02, # in meters
    "downsample": True,
    "min_points": 200,
    "min_fitness": 0.65,
    "max_rmse_multiplier": 2.0,
}


class OnlinePoseTracker:
    """Small, readable incremental pose tracker."""

    def __init__(
        self,
        voxel_size: float = STABLE_CONFIG["voxel_size"],
        icp_threshold: float = STABLE_CONFIG["icp_threshold"],
        downsample: bool = STABLE_CONFIG["downsample"],
        icp_method: o3d.pipelines.registration.TransformationEstimation
        | None = o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        **_: Any,
    ) -> None:
        self.voxel_size = float(voxel_size)
        self.icp_threshold = float(icp_threshold)
        self.downsample = bool(downsample)
        self.icp_method = icp_method

        self.min_points = int(STABLE_CONFIG["min_points"])
        self.min_fitness = float(STABLE_CONFIG["min_fitness"])
        self.max_rmse_multiplier = float(STABLE_CONFIG["max_rmse_multiplier"])

        self.current_pose = np.eye(4, dtype=np.float32)
        self.trajectory: List[np.ndarray] = [self.current_pose.copy()]
        self.is_initialized = False
        self.failed_registrations = 0

    # ----------------------------- helpers ---------------------------------

    def _preprocess(self, pcd: o3d.geometry.PointCloud) -> Optional[o3d.geometry.PointCloud]:
        if pcd is None or len(pcd.points) == 0:
            return None
        out = pcd
        if self.downsample and len(out.points) > 0:
            out = out.voxel_down_sample(self.voxel_size)
        if len(out.points) < self.min_points:
            return None
        if not out.has_normals():
            out.estimate_normals(
                search_param=o3d.geometry.KDTreeSearchParamHybrid(
                    radius=self.voxel_size * 3.0, max_nn=50
                )
            )
        return out

    def _register(
        self,
        source: o3d.geometry.PointCloud,
        target: o3d.geometry.PointCloud,
        *,
        raw_corres: Optional[np.ndarray] = None,
        init: Optional[np.ndarray] = None,
    ):
        
        # ensure that the maximum correspondence indeces are in the source and the target point clouds respectively
        if raw_corres is not None:
                source_length = np.asarray(source.points).shape[0]
                target_length = np.asarray(target.points).shape[0]
                if raw_corres[:, 1].max() >= target_length or raw_corres[:, 0].max() >= source_length:
                    logger.warning("Invalid correspondence indices.")
                    return None

        # visualize correspondences just before the registration to ensure correctness
        # color the source and target point clouds uniformly
        source.paint_uniform_color([0.0, 1.0, 0.0])  # green
        target.paint_uniform_color([1.0, 0.0, 0.0])  # red

        # paint correspondence points in the source with one color and correspondence points in the target with another and visualize both
        if raw_corres is not None:
            source.colors = o3d.utility.Vector3dVector(np.asarray(source.colors))
            target.colors = o3d.utility.Vector3dVector(np.asarray(target.colors))
            for src_idx, tgt_idx in raw_corres:
                logger.debug(f"src_idx: {src_idx}, tgt_idx: {tgt_idx}")
                source.colors[src_idx] = [0.0, 0.0, 1.0]  # blue
                target.colors[tgt_idx] = [1.0, 1.0, 0.0]  # yellow

        # store raw centers
        source_center = source.get_center()
        target_center = target.get_center()

        # center both point clouds
        source.translate(-source.get_center())
        target.translate(-target.get_center())

        if raw_corres is not None and len(raw_corres) > 0:
            corres = o3d.utility.Vector2iVector(np.asarray(raw_corres, dtype=np.int32))
            reg = o3d.pipelines.registration.registration_ransac_based_on_correspondence(
                source, target, corres, self.icp_threshold, self.icp_method
            )
            # apply inverse translation to align centers
            R = reg.transformation[:3, :3]
            t = reg.transformation[:3, 3]

            transformation = np.eye(4)
            transformation[:3, :3] = R
            transformation[:3, 3] = t + target_center - R @ source_center

            return reg, transformation
        else:
            # # standard point-to-plane ICP
            # # apply inverse translation to align centers
            # print("No correspondences provided, using standard ICP.")
            # use only rotation of the current pose
            init_pose = np.linalg.inv(self.current_pose if init is None else init)
            init_pose[:3, 3] = 0.0
            reg = o3d.pipelines.registration.registration_icp(
                source,
                target,
                self.icp_threshold,
                init_pose,
                self.icp_method,
                o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=100),
            )
            R = reg.transformation[:3, :3]
            t = reg.transformation[:3, 3]

            transformation = np.eye(4)
            transformation[:3, :3] = R
            transformation[:3, 3] = t + target_center - R @ source_center
            return reg, transformation

    def _quality_ok(self, fitness: float, rmse: float, n_src: int, n_tgt: int) -> bool:
        if fitness < self.min_fitness:
            return False
        if rmse > (self.icp_threshold * self.max_rmse_multiplier):
            return False
        # overlap estimate (very rough): fitness * min(Nsrc, Ntgt)
        if fitness * min(n_src, n_tgt) < self.min_points:
            return False
        return True

    # ------------------------------- API -----------------------------------

    def update(self, pcd_robot: o3d.geometry.PointCloud, raw_corres=None):
        """Override in subclass to provide a target."""
        raise NotImplementedError

    def reset(self) -> None:
        """Reset tracker state (keeps config)."""
        self.current_pose = np.eye(4, dtype=np.float32)
        self.trajectory = [self.current_pose.copy()]
        self.is_initialized = False
        self.failed_registrations = 0


class StaticTargetPoseTracker(OnlinePoseTracker):
    """Static target tracker (target geometry known/fixed)."""

    def __init__(
        self,
        target: o3d.geometry.TriangleMesh | o3d.geometry.PointCloud,
        *,
        sample_points: int = 300_000,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)

        if isinstance(target, o3d.geometry.TriangleMesh):
            target = target.sample_points_uniformly(sample_points)
        logger.info(f"preprocessing target with {len(target.points)} points")
        self.target_pcd = self._preprocess(target)
        if not self.target_pcd.has_normals():
            self.target_pcd.estimate_normals(
                search_param=o3d.geometry.KDTreeSearchParamHybrid(
                    radius=self.voxel_size * 2.0, max_nn=30
                )
            )

    def update(
        self,
        pcd_robot: o3d.geometry.PointCloud,
        raw_corres=None,
    ) -> Tuple[np.ndarray, o3d.geometry.PointCloud, o3d.geometry.PointCloud, Dict[str, Any]]:
        """Align source → target and return (pose, source, target, metrics)."""
        # src = self._preprocess(pcd_robot)
        src = pcd_robot
        if src is None or len(self.target_pcd.points) < self.min_points:
            # not enough info; keep previous pose
            metrics = {
                "success": False,
                "fitness": 0.0,
                "rmse": float("inf"),
                "source_points": 0 if src is None else len(src.points),
                "target_points": len(self.target_pcd.points),
            }
            return self.current_pose.copy(), pcd_robot, self.target_pcd, metrics

        try:
            logger.debug("Raw correspondences before registration:")
            logger.debug(raw_corres)
            reg,transformation = self._register(src, self.target_pcd, raw_corres=raw_corres, init=None)
            T_src_to_tgt = transformation
            fitness = getattr(reg, "fitness", 0.0)
            rmse = getattr(reg, "inlier_rmse", float("inf"))

            ok = self._quality_ok(fitness, rmse, len(src.points), len(self.target_pcd.points))
            if ok:
                # Pose of target in robot frame = inverse of source→target
                self.current_pose = np.linalg.inv(T_src_to_tgt).astype(np.float32)
                self.trajectory.append(self.current_pose.copy())
                self.is_initialized = True
                self.failed_registrations = 0
            else:
                self.failed_registrations += 1

            metrics = {
                "success": ok,
                "fitness": float(fitness),
                "rmse": float(rmse),
                "failed_registrations": int(self.failed_registrations),
                "source_points": len(src.points),
                "target_points": len(self.target_pcd.points),
            }
            return self.current_pose.copy(), src, self.target_pcd, metrics

        except Exception as e:
            logger.error(f"registration failed: {e}")
            self.failed_registrations += 1
            metrics = {
                "success": False,
                "fitness": 0.0,
                "rmse": float("inf"),
                "failed_registrations": int(self.failed_registrations),
                "source_points": len(src.points),
                "target_points": len(self.target_pcd.points),
            }
            return self.current_pose.copy(), src, self.target_pcd, metrics
