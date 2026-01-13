import numpy as np
import open3d as o3d
import time
from typing import Tuple, Optional, Dict

from calibration.kalibr_detector import RealSenseCamera
from pyorbbecsdk import AlignFilter, Config, OBSensorType, OBStreamType, Pipeline
import pyrealsense2 as rs
from utils.orbbec_utils import frame_to_rgb_image


class CameraIntrinsics:
    """Unified intrinsics class for all camera types"""
    def __init__(self, fx: float, fy: float, cx: float, cy: float, 
                 k1: float = 0.0, k2: float = 0.0, p1: float = 0.0, 
                 p2: float = 0.0, k3: float = 0.0):
        self.fx = fx
        self.fy = fy
        self.ppx = cx  # Using consistent naming
        self.ppy = cy
        self.k1 = k1
        self.k2 = k2
        self.p1 = p1
        self.p2 = p2
        self.k3 = k3


class BaseCamera:
    """Base camera interface"""
    def __init__(self):
        self.depth_scale = None
        self.intrinsics = None
    
    def start(self):
        raise NotImplementedError
    
    def stop(self):
        raise NotImplementedError
    
    def get_aligned_rgbd(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[float]]:
        raise NotImplementedError
    
    def get_intrinsics(self) -> CameraIntrinsics:
        raise NotImplementedError


class OrbbecCamera(BaseCamera):
    """Wrapper class for Orbbec camera"""
    
    def __init__(self):
        super().__init__()
        self.pipeline = None
        self.align_filter = None
        self.depth_scale = 1000.0
        # Default intrinsics - should be calibrated for your specific camera
        self._intrinsics_dict = {
            'fx': 1124.38, 'fy': 1123.93, 'cx': 951.31, 'cy': 543.694,
            'k1': 0.0, 'k2': 0.0, 'p1': 0.0, 'p2': 0.0, 'k3': 0.0
        }

    def start(self):
        """Initialize and start the camera pipeline"""
        self.pipeline = Pipeline()
        config = Config()

        # Get default profiles
        color_profile = self.pipeline.get_stream_profile_list(
            OBSensorType.COLOR_SENSOR).get_default_video_stream_profile()
        depth_profile = self.pipeline.get_stream_profile_list(
            OBSensorType.DEPTH_SENSOR).get_default_video_stream_profile()

        config.enable_stream(color_profile)
        config.enable_stream(depth_profile)
        self.pipeline.enable_frame_sync()
        self.pipeline.start(config)

        self.align_filter = AlignFilter(align_to_stream=OBStreamType.COLOR_STREAM)

    def stop(self):
        if self.pipeline:
            self.pipeline.stop()

    def get_aligned_rgbd(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[float]]:
        """Get aligned RGB and depth frames"""
        # Try multiple times to get valid frames
        for attempt in range(10):
            try:
                frames = self.pipeline.wait_for_frames(1000)
                if frames:
                    break
            except Exception as e:
                print(f"Frame capture attempt {attempt + 1} failed: {e}")
                if attempt == 9:  # Last attempt
                    return None, None, None
        
        # Align frames
        aligned_frames = self.align_filter.process(frames).as_frame_set()
        color_frame = aligned_frames.get_color_frame()
        depth_frame = aligned_frames.get_depth_frame()

        if not color_frame or not depth_frame:
            return None, None, None

        # Convert to numpy arrays
        color_image = frame_to_rgb_image(color_frame)
        if color_image is None:
            return None, None, None

        depth_data = np.frombuffer(
            depth_frame.get_data(), dtype=np.uint16
        ).reshape((depth_frame.get_height(), depth_frame.get_width()))
        depth_data = depth_data.astype(np.float32)
        
        return color_image, depth_data, self.depth_scale

    def get_intrinsics(self) -> CameraIntrinsics:
        return CameraIntrinsics(**self._intrinsics_dict)


class RealSenseCameraWrapper(BaseCamera):
    """Wrapper for RealSense camera to match interface"""
    
    def __init__(self, serial_number: str):
        super().__init__()
        self.camera = RealSenseCamera()
        self.serial_number = serial_number
        self.align = None
    
    def start(self):
        self.camera.initialize_stream(self.serial_number)
        self.align = rs.align(rs.stream.color)
    
    def stop(self):
        self.camera.stop_stream()
    
    def get_aligned_rgbd(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[float]]:
        try:
            frames = self.camera.pipeline.wait_for_frames()
            aligned_frames = self.align.process(frames)
            depth_frame = aligned_frames.get_depth_frame()
            color_frame = aligned_frames.get_color_frame()
            
            if not depth_frame or not color_frame:
                return None, None, None
                
            color_data = np.asanyarray(color_frame.get_data())
            # convert to RGB format
            color_data = color_data[:, :, [2, 1, 0]]  # Convert BGR to RGB
            depth_data = np.asanyarray(depth_frame.get_data())
            depth_scale = depth_frame.get_units()
            
            return color_data, depth_data, depth_scale
            
        except RuntimeError as e:
            print(f"RealSense frame capture failed: {e}")
            return None, None, None
    
    def get_intrinsics(self) -> CameraIntrinsics:
        rs_intrinsics = self.camera.get_intrinsics()
        return CameraIntrinsics(
            fx=rs_intrinsics['fx'], fy=rs_intrinsics['fy'],
            cx=rs_intrinsics['ppx'], cy=rs_intrinsics['ppy'],
            k1=rs_intrinsics['k1'], k2=rs_intrinsics['k2'],
            p1=rs_intrinsics['p1'], p2=rs_intrinsics['p2'],
            k3=rs_intrinsics['k3']
        )


class PointCloudProcessor:
    """Handles point cloud processing operations"""
    
    @staticmethod
    def depth_to_pointcloud(depth: np.ndarray, color: np.ndarray, 
                          intrinsics: CameraIntrinsics, depth_scale: float,
                          depth_range: Tuple[float, float] = (0.1, 1.2)) -> Tuple[np.ndarray, np.ndarray]:
        """Convert depth image to 3D point cloud with undistortion"""
        h, w = depth.shape
        i, j = np.meshgrid(np.arange(w), np.arange(h), indexing='xy')
        
        # Convert depth to meters
        z = depth / depth_scale if depth_scale >= 1 else depth * depth_scale
        
        # Project to normalized coordinates
        x_distorted = (i - intrinsics.ppx) / intrinsics.fx
        y_distorted = (j - intrinsics.ppy) / intrinsics.fy

        # Apply inverse Brown-Conrady distortion model
        r2 = x_distorted**2 + y_distorted**2
        radial_distortion = (1 + intrinsics.k1 * r2 + 
                           intrinsics.k2 * r2**2 + intrinsics.k3 * r2**3)
        
        x_undistorted = (x_distorted * radial_distortion + 
                        2 * intrinsics.p1 * x_distorted * y_distorted + 
                        intrinsics.p2 * (r2 + 2 * x_distorted**2))
        y_undistorted = (y_distorted * radial_distortion + 
                        intrinsics.p1 * (r2 + 2 * y_distorted**2) + 
                        2 * intrinsics.p2 * x_distorted * y_distorted)

        # Convert to 3D coordinates
        x = x_undistorted * z
        y = y_undistorted * z
        xyz = np.stack((x, y, z), axis=-1)
        
        # Filter valid depth range
        mask = (z > depth_range[0]) & (z < depth_range[1])
        points = xyz[mask]
        colors = color[mask]
        
        print(f"Generated {len(points)} points from depth range "
              f"{z.min():.3f}-{z.max():.3f}m (mean: {z.mean():.3f}m)")
        
        return points, colors

    @staticmethod
    def transform_points(points: np.ndarray, extrinsic: np.ndarray) -> np.ndarray:
        """Transform points using extrinsic matrix"""
        points_hom = np.hstack((points, np.ones((points.shape[0], 1))))
        return (extrinsic @ points_hom.T).T[:, :3]

    @staticmethod
    def create_open3d_cloud(points: np.ndarray, colors: np.ndarray) -> o3d.geometry.PointCloud:
        """Create Open3D point cloud from points and colors"""
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        pcd.colors = o3d.utility.Vector3dVector(colors.astype(np.float32) / 255.0)
        return pcd


class ICPRegistration:
    """Handles ICP registration operations"""
    
    def __init__(self, voxel_size: float = 0.02):  # Smaller voxel for better precision
        self.voxel_size = voxel_size
    
    def preprocess_point_cloud(self, pcd: o3d.geometry.PointCloud) -> Tuple[o3d.geometry.PointCloud, o3d.pipelines.registration.Feature]:
        """Preprocess point cloud for ICP registration"""
        print(f"Preprocessing: {len(pcd.points)} -> ", end="")
        
        # Remove outliers first
        pcd_clean, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
        print(f"{len(pcd_clean.points)} (after outlier removal) -> ", end="")
        
        # Downsample
        pcd_down = pcd_clean.voxel_down_sample(self.voxel_size)
        print(f"{len(pcd_down.points)} points")
        
        # Estimate normals with larger search radius for stability
        pcd_down.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(
                radius=self.voxel_size * 3, max_nn=50))
        
        # Orient normals consistently (important for registration)
        pcd_down.orient_normals_consistent_tangent_plane(30)
        
        # Compute FPFH features with larger radius for better distinctiveness
        pcd_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
            pcd_down,
            o3d.geometry.KDTreeSearchParamHybrid(
                radius=self.voxel_size * 8, max_nn=150))
        
        return pcd_down, pcd_fpfh
    
    def global_registration(self, source_down: o3d.geometry.PointCloud, 
                          target_down: o3d.geometry.PointCloud,
                          source_fpfh: o3d.pipelines.registration.Feature, 
                          target_fpfh: o3d.pipelines.registration.Feature) -> o3d.pipelines.registration.RegistrationResult:
        """Execute global registration using RANSAC"""
        distance_threshold = self.voxel_size * 2.0  # More lenient threshold
        print(f"Global registration (threshold: {distance_threshold:.3f})")
        
        result = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
            source_down, target_down, source_fpfh, target_fpfh, True,
            distance_threshold,
            o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
            4,  # More robust estimation
            [
                o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.8),  # More lenient
                o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(distance_threshold)
            ], 
            o3d.pipelines.registration.RANSACConvergenceCriteria(500000, 0.999))  # More iterations
        
        return result
    
    def refine_with_icp(self, source: o3d.geometry.PointCloud, 
                       target: o3d.geometry.PointCloud, 
                       initial_transform: np.ndarray) -> Tuple[np.ndarray, float, float]:
        """Refine registration using point-to-plane ICP"""
        # Ensure normals are estimated
        if not source.has_normals():
            source.estimate_normals(
                o3d.geometry.KDTreeSearchParamHybrid(radius=self.voxel_size * 3, max_nn=50))
        if not target.has_normals():
            target.estimate_normals(
                o3d.geometry.KDTreeSearchParamHybrid(radius=self.voxel_size * 3, max_nn=50))
        
        distance_threshold = self.voxel_size * 1.0
        print(f"ICP refinement (threshold: {distance_threshold:.3f})")
        
        result = o3d.pipelines.registration.registration_icp(
            source, target, distance_threshold, initial_transform,
            o3d.pipelines.registration.TransformationEstimationPointToPlane(),
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=50))
        
        return result.transformation, result.fitness, result.inlier_rmse
    def register_clouds(self, source: o3d.geometry.PointCloud, 
                       target: o3d.geometry.PointCloud) -> Tuple[np.ndarray, Dict[str, float]]:
        """Register source point cloud to target point cloud"""
        print("Registering point clouds...")
        
        # Preprocess
        source_down, source_fpfh = self.preprocess_point_cloud(source)
        target_down, target_fpfh = self.preprocess_point_cloud(target)
        
        # Global registration
        global_result = self.global_registration(source_down, target_down, 
                                               source_fpfh, target_fpfh)
        
        print(f"Global registration - Fitness: {global_result.fitness:.4f}, "
              f"RMSE: {global_result.inlier_rmse:.4f}")
        
        # Check if global registration is reasonable
        if global_result.fitness < 0.1:
            print("WARNING: Low fitness score in global registration!")
        
        # ICP refinement on full resolution clouds
        final_transform, icp_fitness, icp_rmse = self.refine_with_icp(
            source, target, global_result.transformation)
        
        print(f"ICP refinement - Fitness: {icp_fitness:.4f}, RMSE: {icp_rmse:.4f}")
        
        metrics = {
            'global_fitness': global_result.fitness,
            'global_rmse': global_result.inlier_rmse,
            'icp_fitness': icp_fitness,
            'icp_rmse': icp_rmse
        }
        
        return final_transform, metrics


class MultiCameraSystem:
    """Manages multiple cameras and their coordination"""
    
    def __init__(self):
        self.cameras = {}
        self.extrinsics = {}
        self.processor = PointCloudProcessor()
        self.icp = ICPRegistration()
    
    def add_camera(self, name: str, camera: BaseCamera, extrinsic_path: str):
        """Add a camera to the system"""
        self.cameras[name] = camera
        self.extrinsics[name] = np.load(extrinsic_path)
        print(f"Added camera: {name}")
    
    def initialize_cameras(self):
        """Initialize all cameras with retry logic"""
        for name, camera in self.cameras.items():
            if isinstance(camera, OrbbecCamera):
                # Orbbec needs special initialization
                for attempt in range(100):
                    try:
                        print(f"Initializing {name} (attempt {attempt + 1})")
                        camera.start()
                        break
                    except Exception as e:
                        print(f"Initialization failed: {e}")
                        time.sleep(0.1)
                else:
                    raise RuntimeError(f"Failed to initialize {name} after 100 attempts")
            else:
                camera.start()
    
    def capture_frames(self, warmup_frames: int = 10) -> Dict[str, Tuple]:
        """Capture frames from all cameras"""
        print(f"Warming up cameras ({warmup_frames} frames)...")
        
        # Warmup
        for _ in range(warmup_frames):
            for camera in self.cameras.values():
                try:
                    camera.get_aligned_rgbd()
                except Exception as e:
                    print(f"Warmup frame failed: {e}")
        
        # Capture final frames
        frames = {}
        for name, camera in self.cameras.items():
            try:
                color, depth, scale = camera.get_aligned_rgbd()
                intrinsics = camera.get_intrinsics()
                if color is not None and depth is not None:
                    frames[name] = (color, depth, intrinsics, scale)
                    print(f"Captured frame from {name}")
                else:
                    print(f"Failed to capture from {name}")
            except Exception as e:
                print(f"Error capturing from {name}: {e}")
        
        return frames
    
    def process_frames_to_clouds(self, frames: Dict[str, Tuple]) -> Dict[str, o3d.geometry.PointCloud]:
        """Convert frames to point clouds in world coordinates"""
        clouds = {}
        
        for name, (color, depth, intrinsics, scale) in frames.items():
            # Convert to point cloud
            points, colors = self.processor.depth_to_pointcloud(
                depth, color, intrinsics, scale)
            
            # Transform to world coordinates
            points_world = self.processor.transform_points(
                points, self.extrinsics[name])
            
            # Create Open3D cloud
            cloud = self.processor.create_open3d_cloud(points_world, colors)
            clouds[name] = cloud
            
            print(f"Created point cloud for {name}: {len(cloud.points)} points")
        
        return clouds
    
    def save_clouds(self, clouds: Dict[str, o3d.geometry.PointCloud], suffix: str = ""):
        """Save point clouds to files"""
        for name, cloud in clouds.items():
            filename = f"{name}_cloud{suffix}.ply"
            o3d.io.write_point_cloud(filename, cloud)
            print(f"Saved {filename}")
    
    def register_clouds(self, clouds: Dict[str, o3d.geometry.PointCloud], 
                       reference_name: str) -> Tuple[Dict[str, o3d.geometry.PointCloud], Dict[str, Dict]]:
        """Register all clouds to a reference cloud"""
        if reference_name not in clouds:
            raise ValueError(f"Reference cloud '{reference_name}' not found")
        
        reference_cloud = clouds[reference_name]
        registered_clouds = {reference_name: reference_cloud}
        all_metrics = {}
        
        for name, cloud in clouds.items():
            if name == reference_name:
                continue
                
            print(f"\nRegistering {name} to {reference_name}...")
            transform, metrics = self.icp.register_clouds(cloud, reference_cloud)
            registered_cloud = cloud.transform(transform)
            
            registered_clouds[name] = registered_cloud
            all_metrics[name] = metrics
            
            # Save transformation
            np.save(f"transform_{name}_to_{reference_name}.npy", transform)
            
            # Print quality assessment
            if metrics['icp_fitness'] > 0.8:
                quality = "EXCELLENT"
            elif metrics['icp_fitness'] > 0.6:
                quality = "GOOD"
            elif metrics['icp_fitness'] > 0.3:
                quality = "FAIR"
            else:
                quality = "POOR"
            
            print(f"Registration quality: {quality}")
        
        return registered_clouds, all_metrics
    
    def create_combined_cloud(self, clouds: Dict[str, o3d.geometry.PointCloud]) -> o3d.geometry.PointCloud:
        """Combine multiple point clouds into one"""
        all_points = []
        all_colors = []
        
        for name, cloud in clouds.items():
            all_points.append(np.asarray(cloud.points))
            all_colors.append(np.asarray(cloud.colors))
            print(f"{name}: {len(cloud.points)} points")
        
        combined_points = np.vstack(all_points)
        combined_colors = np.vstack(all_colors)
        
        combined_cloud = o3d.geometry.PointCloud()
        combined_cloud.points = o3d.utility.Vector3dVector(combined_points)
        combined_cloud.colors = o3d.utility.Vector3dVector(combined_colors)
        
        print(f"Combined cloud: {len(combined_cloud.points)} points")
        return combined_cloud
    
    def shutdown(self):
        """Stop all cameras"""
        for name, camera in self.cameras.items():
            try:
                camera.stop()
                print(f"Stopped {name}")
            except Exception as e:
                print(f"Error stopping {name}: {e}")


def main():
    """Main execution function"""
    # Create system
    system = MultiCameraSystem()
    
    # Add cameras with their extrinsics
    extrinsic_paths = {
        "realsense_d435": "/home/epon04yc/ontouch/calibration/data/realsense_opposite/robotbase_camera_transform_realsense_opposite_fr4.npy",
        "realsense_d405": "/home/epon04yc/ontouch/calibration/data/realsense/robotbase_camera_transform_realsense_fr4.npy",
        "orbbec": "/home/epon04yc/ontouch/calibration/data/orbbec/robotbase_camera_transform_orbbec_fr4.npy"
    } #TODO:: use cfg file
    
    system.add_camera("realsense_d435", RealSenseCameraWrapper("244222071045"), 
                     extrinsic_paths["realsense_d435"])
    system.add_camera("realsense_d405", RealSenseCameraWrapper("218622278131"), 
                     extrinsic_paths["realsense_d405"])
    system.add_camera("orbbec", OrbbecCamera(), extrinsic_paths["orbbec"])
    
    try:
        # Initialize cameras
        system.initialize_cameras()
        
        # Capture frames
        frames = system.capture_frames(warmup_frames=10)
        
        if not frames:
            print("No frames captured. Exiting.")
            return
        
        # Process to point clouds
        original_clouds = system.process_frames_to_clouds(frames)
        
        # Save original clouds
        system.save_clouds(original_clouds, "_original")
        
        # Create original combined cloud
        combined_original = system.create_combined_cloud(original_clouds)
        o3d.io.write_point_cloud("combined_cloud_original.ply", combined_original)
        
        # Perform ICP registration
        print("\n=== Starting ICP Registration ===")
        reference_camera = "orbbec"  # Use as reference
        registered_clouds, transforms = system.register_clouds(original_clouds, reference_camera)
        
        # Save registered clouds
        system.save_clouds(registered_clouds, "_icp")
        
        # Create combined registered cloud
        combined_registered = system.create_combined_cloud(registered_clouds)
        o3d.io.write_point_cloud("combined_cloud_icp.ply", combined_registered)
        
        print(f"\n=== Registration Complete ===")
        print(f"Files saved:")
        for name in original_clouds.keys():
            print(f"  - {name}_cloud_original.ply, {name}_cloud_icp.ply")
        print(f"  - combined_cloud_original.ply, combined_cloud_icp.ply")
        print(f"  - Transformation matrices: transform_*_to_{reference_camera}.npy")
        
    except Exception as e:
        print(f"Error in main execution: {e}")
        raise
    finally:
        # Always clean up
        system.shutdown()


if __name__ == "__main__":
    main()