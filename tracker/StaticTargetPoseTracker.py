from __future__ import annotations
import numpy as np
import open3d as o3d
from tracker.OnlinePoseTracker import OnlinePoseTracker
from typing import Any
###############################################################################
#                  Static‑target pose tracker (new)                           #
###############################################################################

class StaticTargetPoseTracker(OnlinePoseTracker):
    """Register each frame against a *fixed* reference mesh/point cloud.

    The returned pose is **target‑to‑robot** (i.e. the transform that places the
    ground‑truth mesh into the robot frame).
    """

    def __init__(
        self,
        target: o3d.geometry.TriangleMesh | o3d.geometry.PointCloud,
        *,
        sample_points: int = 800000,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if isinstance(target, o3d.geometry.TriangleMesh):
            target = target.sample_points_uniformly(sample_points)
        self.target_pcd_raw = target
        # self.target_pcd = self._preprocess(self.target_pcd_raw)
        self.target_pcd = self.target_pcd_raw
        self.target_pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(
                radius=self.voxel_size * 2.0, max_nn=30
            )
        )
    # ------------------------------------------------------------------
    def update(self, pcd_robot: o3d.geometry.PointCloud) -> np.ndarray:
        src = self._preprocess(pcd_robot)

        # Use previous pose inverse as a good init (object hardly teleports).
        # trans_init = np.linalg.inv(self.current_pose) if self.is_initialized else np.eye(4)
        trans_init = np.eye(4)
        
        T_src2tgt, fit, rmse, source, target = self._register_pair(src, self.target_pcd, trans_init)
        # Pose of *target* in robot frame is inverse of src→tgt.
        self.current_pose = np.linalg.inv(T_src2tgt)
        self.trajectory.append(self.current_pose.copy())
        self.is_initialized = True
        if self.callback:
            self.callback(self.current_pose, dict(fitness=fit, rmse=rmse))
        return self.current_pose, source, target