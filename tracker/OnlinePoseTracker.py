from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import open3d as o3d
###############################################################################
#                       Incremental pose tracker                              #
###############################################################################

class OnlinePoseTracker:
    """Incremental ICP tracker (source ↔ prev. frame)."""

    def __init__(
        self,
        *,
        voxel_size: float = 0.005,
        icp_threshold: float = 2,
        downsample: bool = True,
        icp_method: o3d.pipelines.registration.TransformationEstimation | None = None,
        callback: Optional[Callable[[np.ndarray, Dict[str, Any]], None]] = None,
    ) -> None:
        self.voxel_size = voxel_size
        self.icp_threshold = icp_threshold
        self.downsample = downsample
        self.icp_method = o3d.pipelines.registration.TransformationEstimationPointToPoint()
        self.callback = callback

        self.current_pose = np.eye(4)
        self.trajectory: List[np.ndarray] = [np.eye(4)]
        self.previous_pcd: Optional[o3d.geometry.PointCloud] = None
        self.is_initialized = False

    # ------------------------------------------------------------------
    def _preprocess(self, pcd: o3d.geometry.PointCloud) -> o3d.geometry.PointCloud:
        pcd_proc = pcd.voxel_down_sample(self.voxel_size) if self.downsample else pcd
        pcd_proc.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(
                radius=self.voxel_size * 2.0, max_nn=30
            )
        )
        return pcd_proc

    def _register_pair(
        self,
        source: o3d.geometry.PointCloud,
        target: o3d.geometry.PointCloud,
        init: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float, float]:
        # double-check that source and target are not None or empty
        if source is None or target is None or len(source.points) == 0 or len(target.points) == 0:
            return np.eye(4), 0.0, 0.0
        reg = o3d.pipelines.registration.registration_icp(
            source,
            target,
            self.icp_threshold,
            init if init is not None else np.eye(4),
            self.icp_method,
        )
        return reg.transformation, reg.fitness, reg.inlier_rmse

    # ------------------------------------------------------------------
    def update(self, pcd_robot: o3d.geometry.PointCloud) -> np.ndarray:  # returns pose_robot
        start = time.time()
        src = self._preprocess(pcd_robot)

        if not self.is_initialized:
            self.previous_pcd = src
            self.is_initialized = True
            return self.current_pose

        T_src2tgt, fit, rmse = self._register_pair(src, self.previous_pcd)
        self.current_pose = self.current_pose @ T_src2tgt  # compose relative
        self.trajectory.append(self.current_pose.copy())
        self.previous_pcd = src

        if self.callback:
            self.callback(self.current_pose, dict(fitness=fit, rmse=rmse))
        return self.current_pose

    # ------------------------------------------------------------------
    def reset(self) -> None:
        self.__init__(
            voxel_size=self.voxel_size,
            icp_threshold=self.icp_threshold,
            downsample=self.downsample,
            icp_method=self.icp_method,
            callback=self.callback,
        )
