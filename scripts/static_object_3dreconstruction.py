"""
Static Object Reconstructor Class

A reusable class for 3D reconstruction of static objects from multiple viewpoints
using depth images, color images, and robot poses.
"""

import json
import os
import numpy as np
import cv2
import open3d as o3d
from typing import List, Tuple, Optional, Dict, Any, Union
from scipy.spatial.distance import cdist
import matplotlib.pyplot as plt


class StaticObjectReconstructor:
    """
    A class for reconstructing 3D models of static objects from multiple viewpoints.
    
    This class handles the complete pipeline from loading multi-view data to generating
    a unified 3D point cloud in a specified reference frame.
    """
    
    def __init__(self, 
                 camera_to_hand_transform: np.ndarray,
                 camera_params: Optional[Tuple[float, float, float, float]] = None,
                 depth_range: Tuple[float, float] = (0.1, 2.0),
                 voxel_size: float = 0.005,
                 use_icp: bool = True,
                 icp_threshold: float = 0.001,
                 icp_max_iterations: int = 100):
        """
        Initialize the reconstructor.
        
        Args:
            camera_to_hand_transform: 4x4 transformation matrix from camera to robot hand
            camera_params: Camera intrinsics (fx, fy, cx, cy). If None, uses default values
            depth_range: Valid depth range in meters (min, max)
            voxel_size: Voxel size for downsampling (0 to disable)
            use_icp: Whether to apply ICP registration for better alignment
            icp_threshold: Distance threshold for ICP convergence
            icp_max_iterations: Maximum ICP iterations
        """
        self.camera_to_hand = camera_to_hand_transform
        self.depth_range = depth_range
        self.voxel_size = voxel_size
        self.use_icp = use_icp
        self.icp_threshold = icp_threshold
        self.icp_max_iterations = icp_max_iterations
        
        # Camera intrinsics
        if camera_params is None:
            self.camera_params = (390.51531982421875, 390.0406188964844, 
                                322.2947082519531, 241.6481475830078)
        else:
            self.camera_params = camera_params
            
        # Storage for processed data
        self.robot_poses = []
        self.point_clouds = []
        self.combined_pcd = None
        self.mesh = None
        self.icp_transformations = []
        self.full_pcds = []  # Store full point clouds before masking
        
    def load_json(self, file_path: str) -> Dict[str, Any]:
        """Load a JSON file and return its content."""
        with open(file_path, "r") as file:
            return json.load(file)
    
    def load_depth_image(self, file_path: str) -> Optional[np.ndarray]:
        """Load a depth image from a file."""
        try:
            depth_image = cv2.imread(file_path, cv2.IMREAD_ANYDEPTH)
            if depth_image is None:
                return None
            return depth_image / 10000.0  # Convert to meters
        except Exception as e:
            print(f"Error loading depth image {file_path}: {e}")
            return None
    
    def load_color_image(self, file_path: str) -> Optional[np.ndarray]:
        """Load a color image from a file."""
        try:
            color_image = cv2.imread(file_path, cv2.IMREAD_COLOR)
            if color_image is None:
                return None
            return cv2.cvtColor(color_image, cv2.COLOR_BGR2RGB)
        except Exception as e:
            print(f"Error loading color image {file_path}: {e}")
            return None
    
    def load_mask_image(self, file_path: str) -> Optional[np.ndarray]:
        """Load a mask image from a file."""
        try:
            mask_image = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
            return mask_image
        except Exception as e:
            print(f"Warning: Could not load mask image {file_path}: {e}")
            return None
    
    def depth_to_pointcloud(self, 
                           depth_image: np.ndarray,
                           color_image: Optional[np.ndarray] = None,
                           mask_image: Optional[np.ndarray] = None,
                           apply_mask: bool = True) -> o3d.geometry.PointCloud:
        """
        Convert depth image to point cloud in camera coordinate frame.
        
        Args:
            depth_image: Depth image in meters
            color_image: RGB color image (optional)
            mask_image: Binary mask image (optional)
            apply_mask: Whether to apply the mask (False for full point clouds)
            
        Returns:
            Point cloud in camera frame
        """
        h, w = depth_image.shape
        fx, fy, cx, cy = self.camera_params
        
        # Create pixel coordinate grids
        x, y = np.meshgrid(np.arange(w), np.arange(h))
        
        # Apply depth range filter
        z = depth_image.copy()
        valid_mask = (z > self.depth_range[0]) & (z < self.depth_range[1])

        # apply a bilateral filter to smooth depth image
        z = cv2.bilateralFilter(z.astype(np.float32), d=9, sigmaColor=0.2, sigmaSpace=0.2)
        
        # Apply mask if provided and requested
        if mask_image is not None and apply_mask:
            mask = mask_image > 0
            valid_mask = valid_mask & mask
            
        z = np.where(valid_mask, z, 0)
        
        # Compute 3D coordinates in camera frame
        x3d = (x - cx) * z / fx
        y3d = (y - cy) * z / fy
        
        # Extract valid points
        x3d_valid = x3d[valid_mask]
        y3d_valid = y3d[valid_mask]
        z_valid = z[valid_mask]
        
        points = np.stack((x3d_valid, y3d_valid, z_valid), axis=-1)
        
        # Create point cloud
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        
        # Add colors if available
        if color_image is not None:
            colors_valid = color_image[valid_mask] / 255.0
            pcd.colors = o3d.utility.Vector3dVector(colors_valid)
            
        return pcd
    
    def get_robot_to_camera_transform(self, robot_pose: Union[Dict, np.ndarray]) -> np.ndarray:
        """
        Get the transformation from robot coordinates to camera coordinates.
        
        Args:
            robot_pose: Robot pose as dict or 4x4 matrix (hand to robot transform)
            
        Returns:
            4x4 transformation matrix from robot to camera
        """
        # Extract hand to robot transform
        if isinstance(robot_pose, dict):
            T_hand_to_robot = np.eye(4)
            T_hand_to_robot[:3, :3] = np.array(robot_pose["rotation_matrix"])
            T_hand_to_robot[:3, 3] = np.array(robot_pose["translation"])
        else:
            T_hand_to_robot = robot_pose
        
        # Robot to hand transform
        T_robot_to_hand = np.linalg.inv(T_hand_to_robot)
        
        # Hand to camera transform
        T_hand_to_camera = np.linalg.inv(self.camera_to_hand)
        
        # Compose transformations: robot -> hand -> camera
        T_robot_to_camera = T_hand_to_camera @ T_robot_to_hand
        
        return T_robot_to_camera
    
    def transform_to_robot_frame(self, pcd: o3d.geometry.PointCloud, 
                               robot_pose: Union[Dict, np.ndarray]) -> o3d.geometry.PointCloud:
        """
        Transform point cloud from camera frame to robot frame.
        
        Args:
            pcd: Point cloud in camera frame
            robot_pose: Robot pose (hand to robot transform)
            
        Returns:
            Point cloud in robot frame
        """
        T_robot_to_camera = self.get_robot_to_camera_transform(robot_pose)
        T_camera_to_robot = np.linalg.inv(T_robot_to_camera)
        
        pcd_robot = pcd.transform(T_camera_to_robot)
        return pcd_robot
    
    def analyze_robot_poses(self) -> Tuple[np.ndarray, float]:
        """
        Analyze robot poses to understand the scanning motion.
        
        Returns:
            Tuple of (center_position, average_radius)
        """
        if not self.robot_poses:
            raise ValueError("No robot poses loaded")
            
        print("\n=== ANALYZING ROBOT POSES ===")
        
        positions = []
        orientations = []
        
        for i, pose in enumerate(self.robot_poses):
            if isinstance(pose, dict):
                translation = np.array(pose["translation"])
                rotation = np.array(pose["rotation_matrix"])
            else:
                translation = pose[:3, 3]
                rotation = pose[:3, :3]
                
            positions.append(translation)
            z_axis = rotation[:, 2]  # Robot Z-axis direction
            orientations.append(z_axis)
            
            if i < 3:  # Show first few poses for debugging
                print(f"Pose {i}:")
                print(f"  Position: [{translation[0]:.3f}, {translation[1]:.3f}, {translation[2]:.3f}]")
                print(f"  Z-axis direction: [{z_axis[0]:.3f}, {z_axis[1]:.3f}, {z_axis[2]:.3f}]")
        
        positions = np.array(positions)
        orientations = np.array(orientations)
        
        # Calculate center and radius
        center = np.mean(positions, axis=0)
        radius = np.mean(np.linalg.norm(positions - center, axis=1))
        
        print(f"Robot motion center: [{center[0]:.3f}, {center[1]:.3f}, {center[2]:.3f}]")
        print(f"Average radius: {radius:.3f}m")
        
        # Check orientation alignment
        center_directions = center - positions
        center_directions = center_directions / np.linalg.norm(center_directions, axis=1, keepdims=True)
        alignment = np.sum(orientations * center_directions, axis=1)
        avg_alignment = np.mean(alignment)
        print(f"Average orientation alignment with center: {avg_alignment:.3f} (1.0 = perfect)")
        
        return center, radius

    def apply_icp_registration(self, reference_idx: int = 0) -> List[np.ndarray]:
        """
        Apply ICP registration to align point clouds more precisely.
        
        Args:
            reference_idx: Index of reference point cloud (usually the first one)
            
        Returns:
            List of transformation matrices applied by ICP
        """
        if not self.full_pcds:  # Use full point clouds for ICP
            raise ValueError("No point clouds loaded for ICP registration")
            
        print("\n=== APPLYING ICP REGISTRATION (on full point clouds) ===")
        
        if reference_idx >= len(self.full_pcds):
            reference_idx = 0
            
        reference_pcd = self.full_pcds[reference_idx]
        reference_pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.02, max_nn=30)
        )

        self.icp_transformations = []
        aligned_pcds = []
        
        # Reference point cloud doesn't need transformation
        aligned_pcds.append(reference_pcd)
        self.icp_transformations.append(np.eye(4))
        
        print(f"Using point cloud {reference_idx} as reference ({len(reference_pcd.points)} points)")
        
        # Prepare reference point cloud for ICP
        if len(reference_pcd.points) > 10000:
            reference_down = reference_pcd.voxel_down_sample(voxel_size=self.voxel_size * 3)
        else:
            reference_down = reference_pcd.voxel_down_sample(voxel_size=self.voxel_size * 2)
        
        reference_down.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.02, max_nn=30)
        )
        reference_down.orient_normals_consistent_tangent_plane(k=10)
        
        for i, pcd in enumerate(self.full_pcds):
            if i == reference_idx:
                continue

            print(f"Aligning point cloud {i} ({len(pcd.points)} points)...")
            
            pcd.estimate_normals(
                search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.02, max_nn=30)
            )
            source_pcd = o3d.geometry.PointCloud()
            source_pcd.points = pcd.points
            source_pcd.colors = pcd.colors if pcd.has_colors() else None
            source_pcd.normals = pcd.normals if pcd.has_normals() else None

            # Downsample source point cloud
            if len(source_pcd.points) > 10000:
                source_down = source_pcd.voxel_down_sample(voxel_size=self.voxel_size * 3)
            else:
                source_down = source_pcd.voxel_down_sample(voxel_size=self.voxel_size * 2)
            
            # Estimate normals for source
            source_down.estimate_normals(
                search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.02, max_nn=30)
            )
            source_down.orient_normals_consistent_tangent_plane(k=10)
            
            # Multi-scale ICP approach
            transformation = np.eye(4)
            
            # Coarse alignment with larger threshold
            coarse_threshold = self.icp_threshold * 5
            print(f"  Coarse ICP (threshold: {coarse_threshold:.4f})...")
            
            reg_coarse = o3d.pipelines.registration.registration_icp(
                source_down, reference_down, coarse_threshold,
                transformation,
                o3d.pipelines.registration.TransformationEstimationPointToPoint(),
                o3d.pipelines.registration.ICPConvergenceCriteria(
                    relative_fitness=1e-8,
                    relative_rmse=1e-8,
                    max_iteration=30
                )
            )
            
            transformation = reg_coarse.transformation
            print(f"    Fitness: {reg_coarse.fitness:.4f}, RMSE: {reg_coarse.inlier_rmse:.6f}")
            
            # Fine alignment with point-to-plane ICP
            # print(f"  Fine ICP (threshold: {self.icp_threshold:.4f})...")
            
            # reg_fine = o3d.pipelines.registration.registration_icp(
            #     source_down, reference_down, self.icp_threshold,
            #     transformation,
            #     o3d.pipelines.registration.TransformationEstimationPointToPlane(),
            #     o3d.pipelines.registration.ICPConvergenceCriteria(
            #         relative_fitness=1e-8,
            #         relative_rmse=1e-8,
            #         max_iteration=self.icp_max_iterations
            #     )
            # )
            
            # final_transformation = reg_fine.transformation
            
            # # Validate transformation quality
            # if reg_fine.fitness < 0.1:  # Poor alignment
            #     print(f"  Warning: Poor ICP fitness ({reg_fine.fitness:.4f}). Using identity transform.")
            #     final_transformation = np.eye(4)
            
            # # Check for extreme transformations
            # translation_norm = np.linalg.norm(final_transformation[:3, 3])
            # if translation_norm > 0.5:  # Adjust threshold based on your object size
            #     print(f"  Warning: Large translation ({translation_norm:.4f}m). Using identity transform.")
            #     final_transformation = np.eye(4)
            
            # self.icp_transformations.append(final_transformation)
            
            # # Apply transformation to original point cloud
            # aligned_pcd = source_pcd.transform(final_transformation)
            aligned_pcd = source_pcd.transform(transformation)
            aligned_pcds.append(aligned_pcd)
            
            # print(f"  Final fitness: {reg_fine.fitness:.4f}, RMSE: {reg_fine.inlier_rmse:.6f}")
            
        # Update point clouds with aligned versions
        self.full_pcds = aligned_pcds
        
        print(f"ICP registration completed for {len(self.full_pcds)} point clouds")
        return self.icp_transformations

    def create_mesh(self, 
                   method: str = "poisson",
                   poisson_depth: int = 9,
                   alpha: float = 0.03,
                   smooth_iterations: int = 5) -> o3d.geometry.TriangleMesh:
        """
        Generate a smooth mesh from the combined point cloud.
        
        Args:
            method: Meshing method ('poisson' or 'ball_pivoting')
            poisson_depth: Depth for Poisson reconstruction (higher = more detail)
            alpha: Alpha value for ball pivoting
            smooth_iterations: Number of smoothing iterations
            
        Returns:
            Generated triangle mesh
        """
        if self.combined_pcd is None:
            raise ValueError("No combined point cloud available. Call reconstruct() first.")
            
        print(f"\n=== CREATING MESH USING {method.upper()} ===")
        
        # Ensure normals are computed
        if not self.combined_pcd.has_normals():
            print("Computing normals...")
            self.combined_pcd.estimate_normals()
            self.combined_pcd.orient_normals_consistent_tangent_plane(100)
        
        if method.lower() == "poisson":
            print(f"Running Poisson reconstruction (depth={poisson_depth})...")
            mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
                self.combined_pcd, depth=poisson_depth
            )
            
            # Remove low-density vertices
            densities = np.asarray(densities)
            density_threshold = np.quantile(densities, 0.1)
            vertices_to_remove = densities < density_threshold
            mesh.remove_vertices_by_mask(vertices_to_remove)
            
        elif method.lower() == "ball_pivoting":
            print(f"Running Ball Pivoting algorithm (alpha={alpha})...")
            # Estimate radius for ball pivoting
            distances = self.combined_pcd.compute_nearest_neighbor_distance()
            avg_dist = np.mean(distances)
            radii = [avg_dist, avg_dist * 2, avg_dist * 4]
            
            mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(
                self.combined_pcd, o3d.utility.DoubleVector(radii)
            )
        else:
            raise ValueError("Method must be 'poisson' or 'ball_pivoting'")
        
        print(f"Generated mesh: {len(mesh.vertices)} vertices, {len(mesh.triangles)} triangles")
        
        # Clean up mesh
        print("Cleaning mesh...")
        mesh.remove_degenerate_triangles()
        mesh.remove_duplicated_triangles()
        mesh.remove_duplicated_vertices()
        mesh.remove_non_manifold_edges()
        
        # Apply smoothing
        if smooth_iterations > 0:
            print(f"Applying {smooth_iterations} smoothing iterations...")
            mesh = mesh.filter_smooth_laplacian(number_of_iterations=smooth_iterations)
        
        # Compute vertex normals for smooth shading
        mesh.compute_vertex_normals()
        
        self.mesh = mesh
        print(f"Final mesh: {len(mesh.vertices)} vertices, {len(mesh.triangles)} triangles")
        
        return mesh
    
    def apply_texture_mapping(self, 
                            texture_resolution: int = 1024,
                            projection_method: str = "cylindrical") -> o3d.geometry.TriangleMesh:
        """
        Apply texture mapping to the mesh using color information from point clouds.
        
        Args:
            texture_resolution: Resolution of the texture map
            projection_method: Projection method ('cylindrical', 'spherical', or 'planar')
            
        Returns:
            Textured mesh
        """
        if self.mesh is None:
            raise ValueError("No mesh available. Call create_mesh() first.")
            
        if not self.combined_pcd.has_colors():
            print("Warning: Point cloud has no colors. Skipping texture mapping.")
            return self.mesh
            
        print(f"\n=== APPLYING TEXTURE MAPPING ({projection_method}) ===")
        
        # Get mesh vertices and colors from point cloud
        mesh_vertices = np.asarray(self.mesh.vertices)
        pcd_points = np.asarray(self.combined_pcd.points)
        pcd_colors = np.asarray(self.combined_pcd.colors)
        
        # Find closest point cloud points to mesh vertices
        print("Mapping colors to mesh vertices...")
        distances = cdist(mesh_vertices, pcd_points)
        closest_indices = np.argmin(distances, axis=1)
        
        # Assign colors to mesh vertices
        vertex_colors = pcd_colors[closest_indices]
        
        # Smooth colors by averaging with neighbors
        print("Smoothing vertex colors...")
        vertex_colors_smooth = self._smooth_vertex_colors(vertex_colors, iterations=3)
        
        self.mesh.vertex_colors = o3d.utility.Vector3dVector(vertex_colors_smooth)
        
        print("Texture mapping completed")
        return self.mesh
    
    def _smooth_vertex_colors(self, colors: np.ndarray, iterations: int = 3) -> np.ndarray:
        """
        Smooth vertex colors using mesh topology.
        
        Args:
            colors: Original vertex colors
            iterations: Number of smoothing iterations
            
        Returns:
            Smoothed vertex colors
        """
        if self.mesh is None:
            return colors
            
        smoothed_colors = colors.copy()
        triangles = np.asarray(self.mesh.triangles)
        
        for _ in range(iterations):
            new_colors = smoothed_colors.copy()
            
            # For each vertex, average with its neighbors
            for triangle in triangles:
                for i in range(3):
                    v1, v2, v3 = triangle[i], triangle[(i+1)%3], triangle[(i+2)%3]
                    # Average color with triangle neighbors
                    new_colors[v1] = (smoothed_colors[v1] + smoothed_colors[v2] + smoothed_colors[v3]) / 3
            
            smoothed_colors = new_colors
            
        return smoothed_colors
    
    def enhance_mesh_quality(self, 
                           subdivision_iterations: int = 1,
                           smoothing_iterations: int = 2) -> o3d.geometry.TriangleMesh:
        """
        Enhance mesh quality through subdivision and smoothing.
        
        Args:
            subdivision_iterations: Number of subdivision iterations
            smoothing_iterations: Number of smoothing iterations
            
        Returns:
            Enhanced mesh
        """
        if self.mesh is None:
            raise ValueError("No mesh available. Call create_mesh() first.")
            
        print(f"\n=== ENHANCING MESH QUALITY ===")
        
        enhanced_mesh = self.mesh
        
        # Apply subdivision for higher resolution
        if subdivision_iterations > 0:
            print(f"Applying {subdivision_iterations} subdivision iterations...")
            for _ in range(subdivision_iterations):
                enhanced_mesh = enhanced_mesh.subdivide_midpoint(number_of_iterations=1)
                
        # Apply additional smoothing
        if smoothing_iterations > 0:
            print(f"Applying {smoothing_iterations} additional smoothing iterations...")
            enhanced_mesh = enhanced_mesh.filter_smooth_laplacian(
                number_of_iterations=smoothing_iterations, lambda_filter=0.5
            )
        
        # Recompute normals
        enhanced_mesh.compute_vertex_normals()
        
        self.mesh = enhanced_mesh
        print(f"Enhanced mesh: {len(enhanced_mesh.vertices)} vertices, {len(enhanced_mesh.triangles)} triangles")
        
        return enhanced_mesh
    
    def load_dataset(self, directory_path: str, mask_subdir: str = "sam2-vid_output") -> None:
        """
        Load dataset from directory containing depth, rgb, and metadata.
        
        Args:
            directory_path: Path to dataset directory
            mask_subdir: Subdirectory name for mask images
        """
        print(f"=== LOADING DATASET FROM {directory_path} ===")
        
        # Load JSON metadata
        json_files = []
        for root, _, files in os.walk(directory_path):
            json_files.extend([
                os.path.join(root, f) 
                for f in files 
                if f.endswith(".json") and f.startswith("metadata_")
            ])
        json_files.sort()
        
        if not json_files:
            raise FileNotFoundError("No metadata JSON files found")
        
        # Extract robot poses
        json_data = [self.load_json(f) for f in json_files]
        self.robot_poses = [
            data["robot_cartesian_pose"] 
            for data in json_data 
            if "robot_cartesian_pose" in data
        ]
        
        print(f"Loaded {len(self.robot_poses)} robot poses")
        
        # Set up image directories
        depth_dir = os.path.join(directory_path, "depth")
        color_dir = os.path.join(directory_path, "rgb")
        mask_dir = os.path.join(directory_path, mask_subdir)
        
        if not os.path.exists(depth_dir):
            raise FileNotFoundError(f"Depth directory not found: {depth_dir}")
        if not os.path.exists(color_dir):
            raise FileNotFoundError(f"Color directory not found: {color_dir}")
            
        # Get depth files
        depth_files = sorted([f for f in os.listdir(depth_dir) if f.endswith(".png")])
        print(f"Found {len(depth_files)} depth images")
        
        # Process each viewpoint - first create full point clouds without masking
        self.full_pcds = []
        self.point_clouds = []
        
        for i, filename in enumerate(depth_files):
            if i >= len(self.robot_poses):
                print(f"Warning: More images than robot poses. Stopping at {i}")
                break
                
            # File paths
            depth_path = os.path.join(depth_dir, filename)
            color_path = os.path.join(color_dir, filename.replace("depth", "rgb"))
            mask_path = os.path.join(mask_dir, filename.replace("depth", "mask_rgb"))
            
            # Load images
            depth_image = self.load_depth_image(depth_path)
            color_image = self.load_color_image(color_path)
            mask_image = self.load_mask_image(mask_path)
            
            if depth_image is None:
                print(f"Warning: Failed to load depth image {filename}")
                continue
            if color_image is None:
                print(f"Warning: Failed to load color image for {filename}")
                
            # Convert to point cloud in camera frame (without masking first)
            pcd_camera_full = self.depth_to_pointcloud(depth_image, color_image, mask_image, apply_mask=False)
            
            if len(pcd_camera_full.points) == 0:
                print(f"Warning: Empty point cloud for image {i}")
                continue
                
            # Transform to robot frame
            pcd_robot_full = self.transform_to_robot_frame(pcd_camera_full, self.robot_poses[i])
            self.full_pcds.append(pcd_robot_full)
            
            # Now create masked point cloud for final reconstruction
            pcd_camera = self.depth_to_pointcloud(depth_image, color_image, mask_image, apply_mask=True)
            if len(pcd_camera.points) > 0:
                pcd_robot = self.transform_to_robot_frame(pcd_camera, self.robot_poses[i])
                self.point_clouds.append(pcd_robot)
            
            if (i + 1) % 8 == 0:
                print(f"Processed {i + 1}/{len(depth_files)} images")
        
        print(f"Successfully loaded {len(self.full_pcds)} full point clouds and {len(self.point_clouds)} masked point clouds")
    
    def reconstruct(self, apply_filtering: bool = True, create_mesh: bool = True) -> o3d.geometry.PointCloud:
        """
        Reconstruct the 3D model by combining all point clouds.
        
        Args:
            apply_filtering: Whether to apply voxel downsampling and outlier removal
            create_mesh: Whether to automatically create a mesh after reconstruction
            
        Returns:
            Combined point cloud
        """
        if not self.point_clouds or not self.full_pcds:
            raise ValueError("No point clouds loaded. Call load_dataset() first.")
            
        print("\n=== RECONSTRUCTING 3D MODEL ===")
        
        # Apply ICP registration on full point clouds if enabled
        if self.use_icp and len(self.full_pcds) > 1:
            self.apply_icp_registration()
            
            # Apply the same transformations to the masked point clouds
            if len(self.icp_transformations) == len(self.point_clouds):
                for i, (pcd, transform) in enumerate(zip(self.point_clouds, self.icp_transformations)):
                    if i == 0:  # Skip reference point cloud
                        continue
                    self.point_clouds[i] = pcd.transform(transform)
        
        # Combine all masked point clouds
        self.combined_pcd = o3d.geometry.PointCloud()

        # Apply outlier removal per pcd before combining
        for pcd in self.point_clouds:
            # Remove radius outlier
            # pcd, _ = pcd.remove_radius_outlier(nb_points=20, radius=self.voxel_size * 2)
            # pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=50, std_ratio=1.0)
            # Remove duplicated points
            # pcd = pcd.remove_duplicated_points()
            self.combined_pcd += pcd
            
        # print(f"Combined point cloud: {len(self.combined_pcd.points)} points")
        
        if apply_filtering:
            # Apply voxel filtering
            if self.voxel_size > 0:
                print(f"Applying voxel filtering with size {self.voxel_size}m...")
                original_size = len(self.combined_pcd.points)
                self.combined_pcd = self.combined_pcd.voxel_down_sample(voxel_size=self.voxel_size)
                print(f"Reduced from {original_size} to {len(self.combined_pcd.points)} points")
            
            # Remove statistical outliers
            print("Removing statistical outliers...")
            self.combined_pcd, outlier_indices = self.combined_pcd.remove_statistical_outlier(
                nb_neighbors=50, std_ratio=1.0)
            # Remove radius outliers
            self.combined_pcd, outlier_indices = self.combined_pcd.remove_radius_outlier(
                nb_points=50, radius=self.voxel_size * 3        
            )

            print(f"Removed {len(outlier_indices)} outlier points")
        
        print(f"Final point cloud: {len(self.combined_pcd.points)} points")
        
        # Create mesh if requested
        if create_mesh:
            self.create_mesh()
            self.apply_texture_mapping()
        
        return self.combined_pcd
    
    def visualize(self, 
                  show_coordinate_frame: bool = True, 
                  show_mesh: bool = True,
                  show_pointcloud: bool = False,
                  window_name: str = "3D Reconstruction") -> None:
        """
        Visualize the reconstructed 3D model.
        
        Args:
            show_coordinate_frame: Whether to show coordinate frame
            show_mesh: Whether to show the mesh (if available)
            show_pointcloud: Whether to show the point cloud
            window_name: Window title
        """
        geometries = []
        
        # Add mesh if available and requested
        if show_mesh and self.mesh is not None:
            geometries.append(self.mesh)
        
        # Add point cloud if requested or if no mesh available
        if show_pointcloud or (show_mesh and self.mesh is None):
            if self.combined_pcd is None:
                raise ValueError("No reconstruction available. Call reconstruct() first.")
            geometries.append(self.combined_pcd)
        
        if not geometries:
            raise ValueError("No geometry to visualize. Enable show_mesh or show_pointcloud.")
        
        if show_coordinate_frame:
            coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1)
            geometries.append(coord_frame)
            
        o3d.visualization.draw_geometries(
            geometries, 
            window_name=window_name,
            width=1200, 
            height=800
        )
    
    def visualize_coordinate_frames(self, show_every_n: int = 4) -> None:
        """
        Visualize coordinate frames to debug transformations.
        
        Args:
            show_every_n: Show every Nth pose to avoid clutter
        """
        if not self.robot_poses:
            raise ValueError("No robot poses loaded")
            
        print("\n=== VISUALIZING COORDINATE FRAMES ===")
        
        geometries = []
        
        # Robot coordinate frame (origin)
        robot_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.2)
        geometries.append(robot_frame)
        
        for i in range(0, len(self.robot_poses), show_every_n):
            pose = self.robot_poses[i]
            
            # Robot hand frame
            if isinstance(pose, dict):
                translation = np.array(pose["translation"])
                rotation = np.array(pose["rotation_matrix"])
            else:
                translation = pose[:3, 3]
                rotation = pose[:3, :3]
                
            hand_transform = np.eye(4)
            hand_transform[:3, :3] = rotation
            hand_transform[:3, 3] = translation
            
            hand_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1)
            hand_frame.transform(hand_transform)
            geometries.append(hand_frame)
            
            # Camera frame
            camera_transform = hand_transform @ self.camera_to_hand
            camera_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.05)
            camera_frame.transform(camera_transform)
            geometries.append(camera_frame)
        
        print(f"Showing coordinate frames for every {show_every_n}th pose")
        print("Red=X, Green=Y, Blue=Z")
        print("Large frame=Robot, Medium=Hand, Small=Camera")
        
        o3d.visualization.draw_geometries(
            geometries, 
            window_name="Coordinate Frames", 
            width=1200, 
            height=800
        )
    
    def save_reconstruction(self, filepath: str, save_mesh: bool = True) -> None:
        """
        Save the reconstructed point cloud and/or mesh to file.
        
        Args:
            filepath: Output file path (.ply, .pcd, etc.)
            save_mesh: Whether to save mesh (if available) instead of point cloud
        """
        if save_mesh and self.mesh is not None:
            success = o3d.io.write_triangle_mesh(filepath, self.mesh)
            if success:
                print(f"Mesh saved to {filepath}")
            else:
                print(f"Failed to save mesh to {filepath}")
        else:
            if self.combined_pcd is None:
                raise ValueError("No reconstruction available. Call reconstruct() first.")
                
            success = o3d.io.write_point_cloud(filepath, self.combined_pcd)
            if success:
                print(f"Point cloud saved to {filepath}")
            else:
                print(f"Failed to save point cloud to {filepath}")
    
    def get_reconstruction_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the reconstruction.
        
        Returns:
            Dictionary with reconstruction statistics
        """
        if self.combined_pcd is None:
            raise ValueError("No reconstruction available. Call reconstruct() first.")
            
        points = np.asarray(self.combined_pcd.points)
        
        stats = {
            'num_points': len(points),
            'num_viewpoints': len(self.point_clouds),
            'bounding_box_min': points.min(axis=0).tolist(),
            'bounding_box_max': points.max(axis=0).tolist(),
            'centroid': points.mean(axis=0).tolist(),
            'has_colors': len(self.combined_pcd.colors) > 0,
            'voxel_size_used': self.voxel_size,
            'icp_applied': self.use_icp and len(self.icp_transformations) > 0,
            'has_mesh': self.mesh is not None,
            'mesh_vertices': len(self.mesh.vertices) if self.mesh else 0,
            'mesh_triangles': len(self.mesh.triangles) if self.mesh else 0
        }
        
        return stats
    
# Example usage
if __name__ == "__main__":
    # Load camera-to-hand transform
    camera_transform_path = "/home/epon04yc/ontouch/calibration/data/d405_hand_mounted/hand_T_camera_transform_d405_hand_mounted_fr4.npy" #TODO:: use cfg file
    camera_to_hand = np.load(camera_transform_path)
        # Initialize reconstructor with ICP enabled
    reconstructor = StaticObjectReconstructor(
        camera_to_hand_transform=camera_to_hand,
        depth_range=(0.07, 0.5),
        voxel_size=0.002,
        use_icp=False,
        icp_threshold=0.05
    )
    
    # Load dataset
    dataset_path = "/home/epon04yc/ontouch/playground/utn_cup/scan_20250529_201711" #TODO:: use cfg file
    reconstructor.load_dataset(dataset_path)
    
    # Analyze robot poses
    center, radius = reconstructor.analyze_robot_poses()
    
    # Visualize coordinate frames (optional)
    # reconstructor.visualize_coordinate_frames()
    
    # Reconstruct 3D model with mesh generation
    reconstruction = reconstructor.reconstruct(apply_filtering=True, create_mesh=False)
    
    # Enhance mesh quality (optional)
    # reconstructor.enhance_mesh_quality(subdivision_iterations=1, smoothing_iterations=2)
    
    # Visualize result (shows mesh by default)
    # reconstructor.visualize(show_mesh=True, show_pointcloud=False)
    
    # Save both point cloud and mesh
    reconstructor.save_reconstruction("reconstruction.ply", save_mesh=False)  # Point cloud
    reconstructor.save_reconstruction("mesh.ply", save_mesh=True)  # Mesh
    
    # Get statistics
    stats = reconstructor.get_reconstruction_stats()
    print("Reconstruction Statistics:")
    for key, value in stats.items():
        print(f"  {key}: {value}")