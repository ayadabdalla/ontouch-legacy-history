import time
import copy
import open3d as o3d

class ContinuousO3DViewer:
    def __init__(self, window_name="OnlineObjectReconstructor"):
        self.vis = o3d.visualization.Visualizer()
        self.vis.create_window(window_name=window_name, visible=True)
        self.vis.poll_events()
        self.vis.update_renderer()

        self._ref_geom = None
        self._obs_geom = None
        self._ref_pcd_orig = None  # store untransformed reference to avoid accumulating transforms

    def init_reference(self, ref_pcd):
        """Call once: set the *static* reference (untransformed) model."""
        self._ref_pcd_orig = copy.deepcopy(ref_pcd)
        self._ref_geom = o3d.geometry.PointCloud()
        self._ref_geom.points = self._ref_pcd_orig.points
        # self._ref_geom.colors = self._ref_pcd_orig.colors
        self._ref_geom.colors = o3d.utility.Vector3dVector(
            [[0.0, 1.0, 0.0] for _ in range(len(self._ref_pcd_orig.points))]
        )
        self.vis.add_geometry(self._ref_geom)

    def init_observation(self, obs_pcd):
        """Call once: create a geometry handle for observations."""
        self._obs_geom = o3d.geometry.PointCloud()
        self._obs_geom.points = obs_pcd.points
        # self._obs_geom.colors = obs_pcd.colors if obs_pcd.has_colors() else self._obs_geom.colors
        # standardize orange color for observations
        self._obs_geom.colors = o3d.utility.Vector3dVector(
        [[1.0, 0.5, 0.0] for _ in range(len(obs_pcd.points))]
        )
        
        self.vis.add_geometry(self._obs_geom)

    def update_reference(self, pose_robot):
        """
        Update the reference geometry with a new pose.
        - pose_robot: 4x4 (numpy) transform for the reference
        """
        # Update transformed reference without accumulating transforms
        ref_tmp = copy.deepcopy(self._ref_pcd_orig)
        transform = pose_robot.copy()
        transform[:3, 3] = 0 # reference and observations are centered at origin
        ref_tmp.transform(transform)
        self._ref_geom.points = ref_tmp.points
        if ref_tmp.has_colors():
            self._ref_geom.colors = ref_tmp.colors

        # Tell Open3D to redraw the reference geometry
        self.vis.update_geometry(self._ref_geom)
        self.vis.poll_events()
        self.vis.update_renderer()

    def update_observation(self, obs_pcd):
        """
        Update the observation geometry with a new pose.
        - pose_robot: 4x4 (numpy) transform for the observation
        - obs_pcd: Open3D PointCloud object for the observation
        """
        obs_transformed = copy.deepcopy(obs_pcd)

        self._obs_geom.points = obs_transformed.points
        # if obs_transformed.has_colors():
        #     self._obs_geom.colors = obs_transformed.colors
        # standardize orange color for observations
        self._obs_geom.colors = o3d.utility.Vector3dVector(
            [[1.0, 0.5, 0.0] for _ in range(len(obs_transformed.points))]
        )
        self.vis.update_geometry(self._obs_geom)
        self.vis.poll_events()
        self.vis.update_renderer()

    def close(self):
        self.vis.destroy_window()
