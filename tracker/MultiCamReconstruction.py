# … your existing imports …
import open3d as o3d
import numpy as np
from tracker.OnlineObjectReconstructor import OnlineObjectReconstructor
from tracker.utils import depth_color_mask_to_rgbd, make_o3d_intrinsics
from tracker.OnlinePoseTracker import OnlinePoseTracker
from tracker.StaticTargetPoseTracker import StaticTargetPoseTracker

class MultiCamReconstruction:
    def __init__(self, cfg, camera_extrinsics, window_size):
        self.cfg = cfg
        self.camera_extrinsics = camera_extrinsics  # dict str→4×4
        self.window_size = window_size              # dict str→(w,h)
        self.pose_reconstructor = None
        self._init_pose_reconstructor()

    def _init_pose_reconstructor(self):
        # only once, using “template” camera intrinsics / extrinsics
        any_cam = next(iter(self.camera_extrinsics))
        cam_int = self.cfg.CAMERA_INTRINSICS[any_cam]
        w, h = self.window_size[any_cam]
        intr = make_o3d_intrinsics(cam_int['fx'], cam_int['fy'],
                                   cam_int['cx'], cam_int['cy'],
                                   w, h)
        cam2robot = self.camera_extrinsics[any_cam]
        gt_mesh = o3d.io.read_triangle_mesh(self.cfg.GT_MESH_PATH)
        gt_mesh.vertices = o3d.utility.Vector3dVector(
            np.asarray(gt_mesh.vertices) / 1000.0
        )
        gt_mesh.compute_vertex_normals()

        self.pose_reconstructor = OnlineObjectReconstructor(
            intrinsics=intr,
            cam2robot=cam2robot,
            gt_mesh=gt_mesh,
            voxel_length=0.004,
            sdf_trunc=0.02,
            pose_tracker_kwargs=self.cfg.POSE_TRACKER_KWARGS,
        )
        print("Pose tracker initialized for merged multi-camera integration")

    def integrate_all_views(
        self,
        color_dict: dict[str, np.ndarray],
        depth_dict: dict[str, np.ndarray],
        mask_dict: dict[str, np.ndarray] | None = None,
        depth_scale: float = 1000.0,
        depth_trunc: float = 3.0,
    ) -> dict[str, np.ndarray]:
        """
        For each camera:
          1) reset intrinsics & extrinsics on the shared reconstructor,
          2) call update(), fusing into the one TSDF volume,
          3) collect that cam’s pose.
        Returns {cam_name: 4x4 pose}.
        """
        poses: dict[str, np.ndarray] = {}
        for cam, cam2robot in self.camera_extrinsics.items():
            # rebuild intrinsics for this camera
            cam_int = self.cfg.CAMERA_INTRINSICS[cam]
            w, h = self.window_size[cam]
            intr = make_o3d_intrinsics(cam_int['fx'], cam_int['fy'],
                                       cam_int['cx'], cam_int['cy'],
                                       w, h)

            # swap them into the reconstructor
            self.pose_reconstructor.intr = intr
            self.pose_reconstructor.cam2robot = cam2robot

            # pull in this frame
            color = color_dict[cam]
            depth = depth_dict[cam]
            mask = mask_dict.get(cam) if mask_dict else None

            # update TSDF & get pose
            pose = self.pose_reconstructor.update(
                color,
                depth,
                mask,
                depth_scale=depth_scale,
                depth_trunc=depth_trunc,
            )
            poses[cam] = pose

        return poses

    def get_fused_mesh(self) -> o3d.geometry.TriangleMesh:
        """Grab the current fused object surface."""
        return self.pose_reconstructor.get_mesh()

    def get_trajectory(self) -> np.ndarray:
        """Get entire pose trajectory from tracker."""
        return self.pose_reconstructor.get_trajectory()


# ---------------------------
# Example usage in your main loop:

system = MultiCamReconstruction(cfg, camera_extrinsics, window_size)

while True:
    # 1) Acquire one synchronized batch of color/depth (and masks) per camera:
    color_batch = { cam: cam_reader[cam].get_color() for cam in camera_extrinsics }
    depth_batch = { cam: cam_reader[cam].get_depth() for cam in camera_extrinsics }
    # optional: masks if you have them
    mask_batch  = { cam: cam_reader[cam].get_mask()  for cam in camera_extrinsics }

    # 2) Fuse them & get per-cam poses:
    poses = system.integrate_all_views(color_batch, depth_batch, mask_batch)

    # 3) (Optional) visualize or store:
    mesh = system.get_fused_mesh()
    o3d.visualization.draw_geometries([mesh])

    # e.g. print out camera poses:
    for cam, T in poses.items():
        print(f"{cam} pose:\n{T}\n")
