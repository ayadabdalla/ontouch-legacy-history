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
                 voxel_size: float = 0.005):
        """
        Initialize the reconstructor.
        
        Args:
            camera_to_hand_transform: 4x4 transformation matrix from camera to robot hand
            camera_params: Camera intrinsics (fx, fy, cx, cy). If None, uses default values
            depth_range: Valid depth range in meters (min, max)
            voxel_size: Voxel size for downsampling (0 to disable)
        """
        self.camera_to_hand = camera_to_hand_transform
        self.depth_range = depth_range
        self.voxel_size = voxel_size
        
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
                           mask_image: Optional[np.ndarray] = None) -> o3d.geometry.PointCloud:
        """
        Convert depth image to point cloud in camera coordinate frame.
        
        Args:
            depth_image: Depth image in meters
            color_image: RGB color image (optional)
            mask_image: Binary mask image (optional)
            
        Returns:
            Point cloud in camera frame
        """
        h, w = depth_image.shape
        fx, fy, cx, cy = self.camera_params
        
        # Create pixel coordinate grids
        x, y = np.meshgrid(np.arange(w), np.arange(h))
        
        # Apply depth range filter
        z = depth_image.copy()
        
        # Apply mask if provided
        if mask_image is not None:
            mask = mask_image > 0
            z = np.where(mask, z, 0)
            
        # Apply depth range filter
        valid_mask = (z > self.depth_range[0]) & (z < self.depth_range[1])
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
        
        # Process each viewpoint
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
                
            # Convert to point cloud in camera frame
            pcd_camera = self.depth_to_pointcloud(depth_image, color_image, mask_image)
            
            if len(pcd_camera.points) == 0:
                print(f"Warning: Empty point cloud for image {i}")
                continue
                
            # Transform to robot frame
            pcd_robot = self.transform_to_robot_frame(pcd_camera, self.robot_poses[i])
            self.point_clouds.append(pcd_robot)
            
            if (i + 1) % 8 == 0:
                print(f"Processed {i + 1}/{len(depth_files)} images")
        
        print(f"Successfully loaded {len(self.point_clouds)} point clouds")
    
    def reconstruct(self, apply_filtering: bool = True) -> o3d.geometry.PointCloud:
        """
        Reconstruct the 3D model by combining all point clouds.
        
        Args:
            apply_filtering: Whether to apply voxel downsampling and outlier removal
            
        Returns:
            Combined point cloud
        """
        if not self.point_clouds:
            raise ValueError("No point clouds loaded. Call load_dataset() first.")
            
        print("\n=== RECONSTRUCTING 3D MODEL ===")
        
        # Combine all point clouds
        self.combined_pcd = o3d.geometry.PointCloud()
        for pcd in self.point_clouds:
            self.combined_pcd += pcd
            
        print(f"Combined point cloud: {len(self.combined_pcd.points)} points")
        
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
                nb_neighbors=20, std_ratio=2.0)
            print(f"Removed {len(outlier_indices)} outlier points")
        
        print(f"Final point cloud: {len(self.combined_pcd.points)} points")
        return self.combined_pcd
    
    def visualize(self, show_coordinate_frame: bool = True, 
                  window_name: str = "3D Reconstruction") -> None:
        """
        Visualize the reconstructed 3D model.
        
        Args:
            show_coordinate_frame: Whether to show coordinate frame
            window_name: Window title
        """
        if self.combined_pcd is None:
            raise ValueError("No reconstruction available. Call reconstruct() first.")
            
        geometries = [self.combined_pcd]
        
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
    
    def save_reconstruction(self, filepath: str) -> None:
        """
        Save the reconstructed point cloud to file.
        
        Args:
            filepath: Output file path (.ply, .pcd, etc.)
        """
        if self.combined_pcd is None:
            raise ValueError("No reconstruction available. Call reconstruct() first.")
            
        success = o3d.io.write_point_cloud(filepath, self.combined_pcd)
        if success:
            print(f"Reconstruction saved to {filepath}")
        else:
            print(f"Failed to save reconstruction to {filepath}")
    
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
            'voxel_size_used': self.voxel_size
        }
        
        return stats


# Example usage
if __name__ == "__main__":
    # Load camera-to-hand transform
    camera_transform_path = "calibration/data/d405_hand_mounted/hand_T_camera_transform_d405_hand_mounted_fr4.npy" #TODO:: use cfg file
    camera_to_hand = np.load(camera_transform_path)
    
    # Initialize reconstructor
    reconstructor = StaticObjectReconstructor(
        camera_to_hand_transform=camera_to_hand,
        depth_range=(0.07, 0.5),
        voxel_size=0.005
    )
    
    # Load dataset
    dataset_path = "/home/epon04yc/ontouch/playground/utn_cup/scan_20250529_201711" #TODO:: use cfg file
    reconstructor.load_dataset(dataset_path)
    
    # Analyze robot poses
    center, radius = reconstructor.analyze_robot_poses()
    
    # Visualize coordinate frames (optional)
    # reconstructor.visualize_coordinate_frames()
    
    # Reconstruct 3D model
    reconstruction = reconstructor.reconstruct(apply_filtering=False)
    
    # Visualize result
    reconstructor.visualize()
    
    # Save reconstruction
    reconstructor.save_reconstruction("reconstruction.ply")
    
    # Get statistics
    stats = reconstructor.get_reconstruction_stats()
    print("Reconstruction Statistics:")
    for key, value in stats.items():
        print(f"  {key}: {value}")