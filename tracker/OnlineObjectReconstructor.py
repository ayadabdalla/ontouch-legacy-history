import time
import open3d as o3d
from typing import Any, Optional
import numpy as np
from tracker.Onlineo3d_viewer import ContinuousO3DViewer
from tracker.utils import depth_color_mask_to_rgbd
from tracker.OnlinePoseTracker import OnlinePoseTracker
from tracker.StaticTargetPoseTracker import StaticTargetPoseTracker
###############################################################################
#            High‑level RGB‑D → pose / mesh reconstructor                     #
###############################################################################

class OnlineObjectReconstructor:
    def __init__(
        self,
        intrinsics: o3d.camera.PinholeCameraIntrinsic,
        cam2robot: np.ndarray,
        *,
        gt_mesh: o3d.geometry.TriangleMesh | o3d.geometry.PointCloud | None = None,
        voxel_length: float = 0.004,
        sdf_trunc: float = 0.02,
        pose_tracker_kwargs: Optional[dict[str, Any]] = None,
        viewer: Optional[ContinuousO3DViewer] = None,
    ) -> None:
        if cam2robot.shape != (4, 4):
            raise ValueError("cam2robot must be 4×4")
        self.intr = intrinsics
        self.cam2robot = cam2robot
        self.viewer = viewer
        kw = pose_tracker_kwargs or {}
        if gt_mesh is not None:
            self.tracker: OnlinePoseTracker = StaticTargetPoseTracker(gt_mesh, **kw)
        else:
            self.tracker = OnlinePoseTracker(**kw)

        self.volume = o3d.pipelines.integration.ScalableTSDFVolume(
            voxel_length=voxel_length,
            sdf_trunc=sdf_trunc,
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
        )

    # ------------------------------------------------------------------
    def update(
        self,
        color: np.ndarray,
        depth: np.ndarray,
        mask: np.ndarray | None = None,
        *,
        depth_scale: float = 1000.0,
        depth_trunc: float = 3.0,
    ) -> np.ndarray:
        rgbd = depth_color_mask_to_rgbd(color, depth, mask,
                                        depth_scale=depth_scale,
                                        depth_trunc=depth_trunc)
        if rgbd is None:
            return np.eye(4)  # No valid data to process
        pcd_cam = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd, self.intr)
        pcd_robot = pcd_cam.transform(self.cam2robot)
        pose_robot = self.tracker.update(pcd_robot)

        if self.viewer is not None:
            # object point cloud observation visualization
            if not self.viewer._ref_geom:
                # Initialize reference geometry if not already done
                self.viewer.init_reference(self.tracker.target_pcd_raw)
            # Initialize observation geometry if not already done
            if not self.viewer._obs_geom and hasattr(self.viewer, '_obs_geom'):
                self.viewer.init_observation(pcd_robot)
        if self.viewer:
            self.viewer.update_reference(pose_robot) if self.viewer else None
            self.viewer.update_observation(pcd_robot) if self.viewer else None
        
        # Integrate into TSDF using camera pose expressed in *volume* coords.
        extr_robot = pose_robot @ np.linalg.inv(self.cam2robot)  # camera→volume
        self.volume.integrate(rgbd, self.intr, np.linalg.inv(extr_robot))
        return pose_robot

    # -------------------- helpers --------------------
    def get_mesh(self) -> o3d.geometry.TriangleMesh:
        mesh = self.volume.extract_triangle_mesh(weight_threshold=4)
        mesh.compute_vertex_normals()
        return mesh

    def get_pose(self) -> np.ndarray:
        return self.tracker.current_pose.copy()

    def get_trajectory(self) -> np.ndarray:
        return np.stack(self.tracker.trajectory)

    def reset(self):
        self.tracker.reset()
        self.volume.reset()