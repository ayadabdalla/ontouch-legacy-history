import time
import copy
import numpy as np
import open3d as o3d

class ContinuousO3DViewer:
    def __init__(self, window_name="OnlineObjectReconstructor"):
        self.vis = o3d.visualization.Visualizer()
        self.vis.create_window(window_name=window_name, visible=True)
        self.vis.poll_events()
        self.vis.update_renderer()

        self._ref_geom = None
        self._obs_geom = None
        self._ref_pcd_original = None  # store untransformed reference to avoid accumulating transforms
        self._ref_axis = None

    def init_reference(self, ref_pcd):
        """Call once: set the *static* reference (untransformed) model."""
        self._ref_pcd_original = copy.deepcopy(ref_pcd)
        self._ref_geom = o3d.geometry.PointCloud()
        self._ref_geom.points = self._ref_pcd_original.points
        self._ref_geom.colors = o3d.utility.Vector3dVector(
            [[0.0, 1.0, 0.0] for _ in range(len(self._ref_pcd_original.points))]
        ) # green color for reference
        self.vis.add_geometry(self._ref_geom)
        # initialize the reference geometry with a coordinate frame
        self._ref_axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1, origin=[0, 0, 0])
        self.vis.add_geometry(self._ref_axis)

    def init_observation(self, obs_pcd):
        """Call once: create a geometry handle for observations."""
        self._obs_geom = o3d.geometry.PointCloud()
        self._obs_geom.points = obs_pcd.points
        self._obs_geom.colors = o3d.utility.Vector3dVector(
        [[1.0, 0.5, 0.0] for _ in range(len(obs_pcd.points))]
        ) # orange color for observations
        # initialize the observation geometry
        self.vis.add_geometry(self._obs_geom)

    def update_reference(self, pose_robot):
        """
        Update the reference geometry with a new pose.
        - pose_robot: 4x4 (numpy) transform for the reference
        """
        # Update transformed reference without accumulating transforms
        ref_tmp = copy.deepcopy(self._ref_pcd_original)
        transform = pose_robot.copy()
        transform[:3, 3] = 0 # reference and observations are centered at origin
        ref_tmp.transform(transform)
        # remove previous reference geometry if it exists
        if self._ref_axis is not None:
            self.vis.remove_geometry(self._ref_axis)
        self._ref_axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1, origin=[0, 0, 0])
        self._ref_axis.transform(transform)
        self.vis.add_geometry(self._ref_axis)
        self._ref_geom.points = ref_tmp.points
        if ref_tmp.has_colors():
            self._ref_geom.colors = ref_tmp.colors

        # Tell Open3D to redraw the reference geometry
        [self.vis.update_geometry(geom) for geom in (self._ref_geom, self._ref_axis)]
        self.vis.poll_events()
        self.vis.update_renderer()

    def update_observation(self, obs_pcd):
        """
        Update the observation geometry with a new pose.
        - pose_robot: 4x4 (numpy) transform for the observation
        - obs_pcd: Open3D PointCloud object for the observation
        """
        obs = copy.deepcopy(obs_pcd)

        self._obs_geom.points = obs.points
        self._obs_geom.colors = o3d.utility.Vector3dVector(
            [[1.0, 0.5, 0.0] for _ in range(len(obs.points))]
        ) # orange color for observations
        self.vis.update_geometry(self._obs_geom)
        self.vis.poll_events()
        self.vis.update_renderer()

    def close(self):
        self.vis.destroy_window()
