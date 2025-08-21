import time
import open3d as o3d
from typing import Any, Optional, Tuple
import numpy as np
import logging

# Import the enhanced tracker
from tracker.OnlinePoseTracker import (
    OnlinePoseTracker, 
    StaticTargetPoseTracker,
    STABLE_CONFIG
)
from tracker.Onlineo3d_viewer import ContinuousO3DViewer
from tracker.utils import correspondences_to_pcd_indices, depth_color_mask_to_rgbd

logger = logging.getLogger(__name__)
logger.disabled = True


class OnlineObjectReconstructor:
    """Enhanced RGB-D to pose/mesh reconstructor with stability improvements."""

    def __init__(
        self,
        intrinsics: o3d.camera.PinholeCameraIntrinsic,
        cam2robot: np.ndarray,
        *,
        gt_mesh: o3d.geometry.TriangleMesh | o3d.geometry.PointCloud | None = None,
        pose_tracker_kwargs: Optional[dict[str, Any]] = None,
        viewer: Optional[ContinuousO3DViewer] = None,
        enable_quality_monitoring: bool = True,
        min_update_interval: float = 0.033,  # ~30 FPS max
    ) -> None:
        if cam2robot.shape != (4, 4):
            raise ValueError("cam2robot must be 4×4")
        
        self.intr = intrinsics
        self.cam2robot = cam2robot
        self.viewer = viewer
        self.enable_quality_monitoring = enable_quality_monitoring
        self.min_update_interval = min_update_interval
        
        # Quality monitoring
        self.last_update_time = 0.0
        self.update_count = 0
        self.successful_updates = 0
        self.quality_history = []
        self.pose_stability_history = []
        
        # Merge default stable config with user kwargs
        tracker_kwargs = STABLE_CONFIG.copy()
        if pose_tracker_kwargs:
            tracker_kwargs.update(pose_tracker_kwargs)
        
        # Create appropriate tracker
        if gt_mesh is not None:
            self.tracker: OnlinePoseTracker = StaticTargetPoseTracker(
                gt_mesh, **tracker_kwargs
            )
        else:
            self.tracker = OnlinePoseTracker(**tracker_kwargs)
        
        logger.info(f"Reconstructor initialized with tracker: {type(self.tracker).__name__}")

    def _validate_input_data(
        self, 
        color: np.ndarray, 
        depth: np.ndarray, 
        mask: np.ndarray | None = None
    ) -> bool:
        """Validate input RGB-D data quality."""
        
        # Check array shapes and types
        if color.ndim != 3 or depth.ndim != 2:
            logger.error(f"Invalid input shapes: color={color.shape}, depth={depth.shape}")
            return False
        
        if color.shape[:2] != depth.shape:
            logger.error(f"Color/depth size mismatch: {color.shape[:2]} vs {depth.shape}")
            return False
        
        # Check for valid depth data
        valid_depth_ratio = np.sum(depth > 0) / depth.size
        if valid_depth_ratio < 0.1:  # Less than 10% valid depth
            logger.warning(f"Low valid depth ratio: {valid_depth_ratio:.3f}")
            return False
        
        # Check mask if provided
        if mask is not None:
            if mask.shape != depth.shape:
                logger.error(f"Mask shape mismatch: {mask.shape} vs {depth.shape}")
                return False
            
            mask_ratio = np.sum(mask > 0) / mask.size
            if mask_ratio < 0.001:  # Less than 0.1% masked area
                logger.warning(f"Very small mask ratio: {mask_ratio:.3f}")
                return False
        
        return True

    def _monitor_pose_stability(self, pose: np.ndarray) -> dict:
        """Monitor pose stability metrics."""
        stability_metrics = {
            'translation_stability': 1.0,
            'rotation_stability': 1.0,
            'overall_stability': 1.0
        }
        
        if len(self.tracker.trajectory) < 3:
            return stability_metrics
        
        try:
            # Get recent poses
            recent_poses = self.tracker.trajectory[-5:]  # Last 5 poses
            
            # Translation stability (variance in recent translations)
            translations = np.array([p[:3, 3] for p in recent_poses])
            translation_var = np.mean(np.var(translations, axis=0))
            stability_metrics['translation_stability'] = max(0.0, 1.0 - translation_var * 1000)
            
            # Rotation stability (angular variance)
            from scipy.spatial.transform import Rotation
            rotations = [Rotation.from_matrix(p[:3, :3]) for p in recent_poses]
            
            if len(rotations) > 1:
                angular_diffs = []
                for i in range(1, len(rotations)):
                    relative_rot = rotations[i] * rotations[i-1].inv()
                    angular_diffs.append(relative_rot.magnitude())
                
                angular_var = np.var(angular_diffs)
                stability_metrics['rotation_stability'] = max(0.0, 1.0 - angular_var * 10)
            
            # Overall stability
            stability_metrics['overall_stability'] = (
                stability_metrics['translation_stability'] * 0.6 + 
                stability_metrics['rotation_stability'] * 0.4
            )
            
        except Exception as e:
            logger.warning(f"Stability monitoring failed: {e}")
        
        return stability_metrics

    def update(
        self,
        color: np.ndarray,
        depth: np.ndarray,
        mask: np.ndarray | None = None,
        point_correspondences: Optional[list[tuple[int, int]]] = None,
        *,
        depth_scale: float = 1000.0,
        depth_trunc: float = 3.0,
        force_update: bool = False,
    ) -> Tuple[np.ndarray, dict]:
        """
        Enhanced update with quality monitoring and throttling.
        
        Returns:
            Tuple of (pose, quality_metrics)
        """
        
        current_time = time.time()
        self.update_count += 1
        
        # Initialize quality metrics
        quality_metrics = {
            'success': False,
            'fitness': 0.0,
            'rmse': float('inf'),
            'processing_time': 0.0,
            'frame_rate': 0.0,
            'stability_metrics': {},
            'input_validation': False,
            'point_count': 0,
        }
        
        start_time = current_time
        
        # Rate limiting (unless forced)
        if not force_update and (current_time - self.last_update_time) < self.min_update_interval:
            quality_metrics['frame_rate'] = 1.0 / (current_time - self.last_update_time) if self.last_update_time > 0 else 0
            return self.get_pose(), quality_metrics
        
        # Input validation
        if not self._validate_input_data(color, depth, mask):
            logger.warning("Input validation failed")
            return self.get_pose(), quality_metrics
        
        quality_metrics['input_validation'] = True
        
        try:
            # Create RGBD image
            rgbd = depth_color_mask_to_rgbd(
                color, depth, mask,
                depth_scale=depth_scale,
                depth_trunc=depth_trunc
            )
            
            if rgbd is None:
                logger.warning("Failed to create RGBD image")
                return None, None
            
            # Create point cloud
            pcd_cam = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd, self.intr)
            if len(pcd_cam.points) == 0:
                logger.warning("Empty point cloud from RGBD")
                return None, None
            
            # Transform to robot frame
            pcd_robot = pcd_cam.transform(self.cam2robot)
            # Now map pixels to indices in pcd_robot:
            if len(point_correspondences) == 0:
                print("No correspondences provided")
                return np.eye(4), quality_metrics
            else:
                print(f"Processing {point_correspondences.shape} correspondences")
                point_correspondences = point_correspondences[:,-1,:,:]
            indices, points_robot, valid, d2 = correspondences_to_pcd_indices(
                point_correspondences,
                depth=depth,              # same depth used to build rgbd
                mask=mask,                # enforce the same mask used for PCD
                intr=self.intr,
                cam2robot=self.cam2robot,
                pcd_robot=pcd_robot,
                depth_scale=depth_scale,
                depth_trunc=depth_trunc,
                radius=0.01,              # e.g., 1 cm gating (tune as needed) or None for plain NN
            )

            # Filter to good matches for ICP
            good = (indices >= 0) & valid
            print(f"Good correspondences: {np.sum(good)} / {len(indices)}")
            icp_seed_indices = indices[good]
            icp_seed_points = points_robot[good]  # 3D points in robot frame

            icp_reference_indices = np.arange(icp_seed_indices) #TODO:: select reference indices based on your logic
            # create a pair of correspondences
            raw_corres = np.stack((icp_seed_indices, icp_reference_indices), axis=1)

            if np.sum(good) > 0:
                breakpoint()
            quality_metrics['point_count'] = len(pcd_robot.points)
            
            # Update tracker
            pose_robot, source, target, quality_metrics = self.tracker.update(pcd_robot,raw_corres)

            # Extract quality metrics from tracker
            if hasattr(self.tracker, 'failed_registrations'):
                quality_metrics['failed_registrations'] = self.tracker.failed_registrations
            
            # Monitor stability
            if self.enable_quality_monitoring:
                quality_metrics['stability_metrics'] = self._monitor_pose_stability(pose_robot)
            
            # Update viewer
            if self.viewer is not None:
                self._update_viewer(source, target, pose_robot)
            
            # Mark as successful
            quality_metrics['success'] = True
            self.successful_updates += 1
            self.last_update_time = current_time
            
        except Exception as e:
            logger.error(f"Update failed: {e}")
            pose_robot = None
        
        # Calculate processing metrics
        quality_metrics['processing_time'] = time.time() - start_time
        if self.last_update_time > 0:
            delta_t = max(current_time - self.last_update_time, 1e-6)
            frame_rate = 1.0 / delta_t
        else:
            frame_rate = 0.0

        quality_metrics['frame_rate'] = frame_rate
        self.last_update_time = current_time
        
        # Store quality history for monitoring
        if self.enable_quality_monitoring:
            self.quality_history.append(quality_metrics.copy())
            if len(self.quality_history) > 100:  # Keep last 100 frames
                self.quality_history.pop(0)
        
        return pose_robot, quality_metrics

    def _update_viewer(
        self, 
        source: o3d.geometry.PointCloud, 
        target: o3d.geometry.PointCloud, 
        pose: np.ndarray
    ) -> None:
        """Update 3D viewer with current tracking results."""
        try:
            # Initialize reference geometry if not already done
            if not hasattr(self.viewer, '_ref_geom') or not self.viewer._ref_geom:
                self.viewer.init_reference(target)
            
            # Initialize observation geometry if not already done
            if (not hasattr(self.viewer, '_obs_geom') or not self.viewer._obs_geom) and source is not None:
                self.viewer.init_observation(source)
            
            # Update viewer with current data
            if hasattr(self.viewer, 'update_reference'):
                self.viewer.update_reference(pose)
            
            if hasattr(self.viewer, 'update_observation') and source is not None:
                self.viewer.update_observation(source)
                
        except Exception as e:
            logger.warning(f"Viewer update failed: {e}")

    def get_pose(self) -> np.ndarray:
        """Get current pose estimate."""
        return self.tracker.current_pose.copy()

    def get_trajectory(self) -> np.ndarray:
        """Get full trajectory history."""
        if len(self.tracker.trajectory) == 0:
            return np.array([np.eye(4)])
        return np.stack(self.tracker.trajectory)

    def get_quality_summary(self) -> dict:
        """Get summary of tracking quality metrics."""
        if not self.enable_quality_monitoring or len(self.quality_history) == 0:
            return {}
        
        try:
            recent_quality = self.quality_history[-10:]  # Last 10 frames
            
            summary = {
                'total_updates': self.update_count,
                'successful_updates': self.successful_updates,
                'success_rate': self.successful_updates / max(1, self.update_count),
                'avg_processing_time': np.mean([q['processing_time'] for q in recent_quality]),
                'avg_frame_rate': np.mean([q['frame_rate'] for q in recent_quality if q['frame_rate'] > 0]),
                'avg_fitness': np.mean([q['fitness'] for q in recent_quality if q['success']]),
                'avg_rmse': np.mean([q['rmse'] for q in recent_quality if q['success'] and q['rmse'] != float('inf')]),
            }
            
            # Stability metrics
            stability_data = [q['stability_metrics'] for q in recent_quality if q.get('stability_metrics')]
            if stability_data:
                summary['avg_translation_stability'] = np.mean([s.get('translation_stability', 0) for s in stability_data])
                summary['avg_rotation_stability'] = np.mean([s.get('rotation_stability', 0) for s in stability_data])
                summary['avg_overall_stability'] = np.mean([s.get('overall_stability', 0) for s in stability_data])
            
            return summary
            
        except Exception as e:
            logger.warning(f"Quality summary calculation failed: {e}")
            return {}

    def is_tracking_stable(self, stability_threshold: float = 0.7) -> bool:
        """Check if tracking is currently stable."""
        if not self.enable_quality_monitoring or len(self.quality_history) == 0:
            return True  # Assume stable if not monitoring
        
        try:
            recent_quality = self.quality_history[-5:]  # Last 5 frames
            
            # Check success rate
            success_rate = sum(1 for q in recent_quality if q['success']) / len(recent_quality)
            if success_rate < 0.8:  # Less than 80% success
                return False
            
            # Check stability metrics
            stability_data = [q['stability_metrics'] for q in recent_quality if q.get('stability_metrics')]
            if stability_data:
                avg_stability = np.mean([s.get('overall_stability', 0) for s in stability_data])
                return avg_stability >= stability_threshold
            
            return True  # Default to stable
            
        except Exception as e:
            logger.warning(f"Stability check failed: {e}")
            return True

    def reset(self) -> None:
        """Reset tracker and quality monitoring."""
        self.tracker.reset()
        
        # Reset quality monitoring
        self.update_count = 0
        self.successful_updates = 0
        self.last_update_time = 0.0
        self.quality_history.clear()
        self.pose_stability_history.clear()
        
        logger.info("Enhanced reconstructor reset")

    def configure_stability_parameters(self, **kwargs) -> None:
        """Configure stability parameters at runtime."""
        
        configurable_params = [
            'max_velocity_threshold',
            'max_angular_velocity_threshold', 
            'min_fitness',
            'enable_smoothing',
            'enable_validation',
            'enable_multiscale',
        ]
        
        updated_params = []
        for param, value in kwargs.items():
            if param in configurable_params and hasattr(self.tracker, param):
                setattr(self.tracker, param, value)
                updated_params.append(f"{param}={value}")
        
        if updated_params:
            logger.info(f"Updated stability parameters: {', '.join(updated_params)}")
        else:
            logger.warning("No valid parameters provided for configuration")

    def get_diagnostics(self) -> dict:
        """Get comprehensive diagnostics information."""
        
        diagnostics = {
            'tracker_type': type(self.tracker).__name__,
            'is_initialized': self.tracker.is_initialized,
            'current_pose': self.get_pose().tolist(),
            'trajectory_length': len(self.tracker.trajectory),
            'failed_registrations': getattr(self.tracker, 'failed_registrations', 0),
            'quality_summary': self.get_quality_summary(),
            'is_stable': self.is_tracking_stable(),
        }
        
        # Add tracker-specific diagnostics
        if hasattr(self.tracker, 'target_pcd'):
            diagnostics['target_points'] = len(self.tracker.target_pcd.points)
        
        # Add configuration info
        diagnostics['config'] = {
            'voxel_size': self.tracker.voxel_size,
            'icp_threshold': self.tracker.icp_threshold,
            'enable_smoothing': getattr(self.tracker, 'enable_smoothing', False),
            'enable_validation': getattr(self.tracker, 'enable_validation', False),
            'enable_multiscale': getattr(self.tracker, 'enable_multiscale', False),
        }
        
        return diagnostics

    def save_trajectory(self, filepath: str) -> None:
        """Save trajectory to file."""
        try:
            trajectory = self.get_trajectory()
            np.save(filepath, trajectory)
            logger.info(f"Trajectory saved to {filepath}")
        except Exception as e:
            logger.error(f"Failed to save trajectory: {e}")

    def load_trajectory(self, filepath: str) -> None:
        """Load trajectory from file."""
        try:
            trajectory = np.load(filepath)
            self.tracker.trajectory = [pose for pose in trajectory]
            if len(self.tracker.trajectory) > 0:
                self.tracker.current_pose = self.tracker.trajectory[-1].copy()
                self.tracker.is_initialized = True
            logger.info(f"Trajectory loaded from {filepath}")
        except Exception as e:
            logger.error(f"Failed to load trajectory: {e}")