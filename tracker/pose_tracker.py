"""online_pose_tracker.py – v2
==============================
Real‑time 6‑DoF pose tracking and **online reconstruction** from an RGB‑D
stream with masks – **now with registration against a known, full‑resolution
*ground‑truth mesh*.  All poses are reported in the *robot (base) frame* so you
can directly compare them to robot logs.

Key additions
-------------
* **`StaticTargetPoseTracker`** – registers each incoming point cloud to a *static* reference
  mesh/point cloud instead of the previous frame, returning the object pose in
  the robot frame (i.e. the transform GT‑mesh → robot).
* **`OnlineObjectReconstructor`** accepts an optional `gt_mesh` parameter; when
  provided, it will automatically switch to `StaticTargetPoseTracker`.

The original incremental `OnlinePoseTracker` is still here; choose the tracker
that fits your experiment.

Quick start
~~~~~~~~~~~
```python
import numpy as np, open3d as o3d
from online_pose_tracker import OnlineObjectReconstructor, make_o3d_intrinsics

intr = make_o3d_intrinsics(615, 615, 320, 240, 640, 480)
cam2robot = np.loadtxt("extrinsics_cam_to_base.txt")

# ↳ full object mesh in *object‑local* coordinates
gt_mesh = o3d.io.read_triangle_mesh("object_gt.ply")

recon = OnlineObjectReconstructor(
    intr, cam2robot, gt_mesh=gt_mesh,
    pose_tracker_kwargs=dict(voxel_size=0.003),
)

for color, depth, mask in my_rgbd_stream():
    pose_robot = recon.update(color, depth, mask)
    print("T_gtMesh_to_robot =\n", pose_robot)
```
"""
from __future__ import annotations

import time
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import open3d as o3d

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

    depth_o3d = (
        o3d.geometry.Image(depth.astype(np.uint16))
        if depth.dtype != np.float32
        else o3d.geometry.Image(depth.copy())
    )
    color_o3d = o3d.geometry.Image(color.astype(np.uint8))
    return o3d.geometry.RGBDImage.create_from_color_and_depth(
        color_o3d,
        depth_o3d,
        depth_scale=depth_scale,
        depth_trunc=depth_trunc,
        convert_rgb_to_intensity=False,
    )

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
        sample_points: int = 5000,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if isinstance(target, o3d.geometry.TriangleMesh):
            target = target.sample_points_uniformly(sample_points)
        self.target_pcd_raw = target
        self.target_pcd = self._preprocess(self.target_pcd_raw)

    # ------------------------------------------------------------------
    def update(self, pcd_robot: o3d.geometry.PointCloud) -> np.ndarray:
        src = self._preprocess(pcd_robot)

        # Use previous pose inverse as a good init (object hardly teleports).
        # trans_init = np.linalg.inv(self.current_pose) if self.is_initialized else np.eye(4)
        trans_init = np.eye(4)
        
        T_src2tgt, fit, rmse = self._register_pair(src, self.target_pcd, trans_init)
        # Pose of *target* in robot frame is inverse of src→tgt.
        self.current_pose = np.linalg.inv(T_src2tgt)
        self.trajectory.append(self.current_pose.copy())
        self.is_initialized = True
        if self.callback:
            self.callback(self.current_pose, dict(fitness=fit, rmse=rmse))
        return self.current_pose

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
    ) -> None:
        if cam2robot.shape != (4, 4):
            raise ValueError("cam2robot must be 4×4")
        self.intr = intrinsics
        self.cam2robot = cam2robot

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
        pcd_cam = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd, self.intr)
        pcd_robot = pcd_cam.transform(self.cam2robot)
        pose_robot = self.tracker.update(pcd_robot)
        if mask is not None:
            breakpoint()  # TODO: handle mask in TSDF integration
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

###############################################################################
#                          Minimal CLI demo                                   #
###############################################################################

def _demo() -> None:  # pragma: no cover
    import cv2
    print("Demo on a handful of PNGs …")

    intr = make_o3d_intrinsics(615, 615, 320, 240, 640, 480)
    cam2robot = np.eye(4)
    gt_mesh = o3d.geometry.TriangleMesh.create_sphere(radius=0.05)  # stand‑in

    recon = OnlineObjectReconstructor(intr, cam2robot, gt_mesh=gt_mesh)

    frames_dir = Path(__file__).parent / "demo_frames"
    for idx in range(5):
        color = cv2.cvtColor(cv2.imread(frames_dir / f"color_{idx}.png"), cv2.COLOR_BGR2RGB)
        depth = cv2.imread(frames_dir / f"depth_{idx}.png", cv2.IMREAD_UNCHANGED)
        mask = cv2.imread(frames_dir / f"mask_{idx}.png", cv2.IMREAD_GRAYSCALE) > 0
        pose = recon.update(color, depth, mask)
        print(f"frame {idx}: tz = {pose[2,3]:.3f} m")

    o3d.visualization.draw_geometries([recon.get_mesh()])


if __name__ == "__main__":
    _demo()
