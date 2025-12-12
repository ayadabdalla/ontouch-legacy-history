import time
import copy
import numpy as np
import open3d as o3d

class ContinuousO3DViewer:
    def __init__(self, window_name="OnlineObjectReconstructor"):
        self.vis = o3d.visualization.Visualizer()
        self.vis.create_window(window_name=window_name, visible=True)
        
        # Initialize geometry objects once
        self._ref_geom = o3d.geometry.PointCloud()
        self._obs_geom = o3d.geometry.PointCloud()
        self._ref_axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1, origin=[0, 0, 0])
        
        # Store original reference data
        self._ref_pcd_original = None
        self._geometries_added = False
        
        # Pre-allocate color arrays for better performance
        self._ref_colors = None
        self._obs_colors = None

        self._ref_initialized = False
        self._obs_initialized = False

    def init_reference(self, ref_pcd):
        """Initialize the reference point cloud (call once)."""
        self._ref_pcd_original = copy.deepcopy(ref_pcd)
        
        # Pre-allocate color array
        num_points = len(self._ref_pcd_original.points)
        self._ref_colors = np.tile([0.0, 1.0, 0.0], (num_points, 1))  # Green
        
        # Set initial geometry
        self._ref_geom.points = self._ref_pcd_original.points
        self._ref_geom.colors = o3d.utility.Vector3dVector(self._ref_colors)
        
        # Add geometries to visualizer once
        if not self._geometries_added:
            self.vis.add_geometry(self._ref_geom)
            self.vis.add_geometry(self._ref_axis)
            self._geometries_added = True
            
        self._update_display()

    def init_observation(self, obs_pcd):
        """Initialize the observation point cloud (call once)."""
        # Pre-allocate color array
        num_points = len(obs_pcd.points)
        self._obs_colors = np.tile([1.0, 0.5, 0.0], (num_points, 1))  # Orange
        
        # Set initial geometry
        self._obs_geom.points = obs_pcd.points
        self._obs_geom.colors = o3d.utility.Vector3dVector(self._obs_colors)
        
        # Add geometry if not already added
        if not hasattr(self, '_obs_added'):
            self.vis.add_geometry(self._obs_geom)
            self._obs_added = True
            
        self._update_display()

    def update_reference(self, pose_robot):
        """Update reference geometry with new pose."""
        if self._ref_pcd_original is None:
            print("Warning: Reference not initialized. Call init_reference() first.")
            return
            
        # Create transform (avoid modifying original pose)
        transform = pose_robot.copy()
        transform[:3, 3] = 0  # Center at origin
        
        # Transform the original reference (avoid accumulation)
        ref_transformed = copy.deepcopy(self._ref_pcd_original)
        ref_transformed.transform(transform)
        
        # Update geometries in place
        self._ref_geom.points = ref_transformed.points
        self._ref_geom.colors = o3d.utility.Vector3dVector(self._ref_colors)
        
        # Transform and update axis
        self._ref_axis.clear()
        temp_axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1, origin=[0, 0, 0])
        temp_axis.transform(transform)
        self._ref_axis += temp_axis
        
        # Update display
        self.vis.update_geometry(self._ref_geom)
        self.vis.update_geometry(self._ref_axis)
        self._update_display()

    def update_observation(self, obs_pcd):
        """Update observation geometry with new point cloud."""
        # Resize color array if needed
        num_points = len(obs_pcd.points)
        if self._obs_colors is None or len(self._obs_colors) != num_points:
            self._obs_colors = np.tile([1.0, 0.5, 0.0], (num_points, 1))
        
        # Update geometry in place
        self._obs_geom.points = obs_pcd.points
        self._obs_geom.colors = o3d.utility.Vector3dVector(self._obs_colors)
        
        # Add geometry if not already added
        if not hasattr(self, '_obs_added'):
            self.vis.add_geometry(self._obs_geom)
            self._obs_added = True
        
        # Update display
        self.vis.update_geometry(self._obs_geom)
        self._update_display()
    
    def _update_display(self):
        """Centralized display update to avoid redundancy."""
        self.vis.poll_events()
        self.vis.update_renderer()

    def close(self):
        """Clean shutdown of the visualizer."""
        self.vis.destroy_window()