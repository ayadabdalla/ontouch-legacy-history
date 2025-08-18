from __future__ import annotations
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np
import open3d as o3d
import logging
from scipy.spatial.transform import Rotation, Slerp
from collections import deque


logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')

# Stable configuration parameters
STABLE_CONFIG = {
    'voxel_size': 0.003,
    'icp_threshold': 0.02,
    'downsample': True,
    'max_correspondence_distance': 0.05,
    'relative_fitness': 1e-6,
    'relative_rmse': 1e-6,
    'max_iteration': 50,
    'min_points': 100,
    'min_scene_volume': 1e-6,
    'max_velocity_threshold': 0.1 * 10,
    'max_angular_velocity_threshold': 0.2 * 20,
    'smoothing_window': 5,
    'min_fitness': 0.3,
    'max_rmse_multiplier': 2.0,
    'min_overlap_points': 100,
}


class OnlinePoseTracker:
    """Highly stabilized incremental ICP tracker with robust registration."""

    def __init__(
        self,
        voxel_size: float = STABLE_CONFIG['voxel_size'],
        icp_threshold: float = STABLE_CONFIG['icp_threshold'],
        downsample: bool = STABLE_CONFIG['downsample'],        
        icp_method: (
            o3d.pipelines.registration.TransformationEstimation | None
        ) = o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        enable_smoothing: bool = False,
        enable_validation: bool = True,
        enable_multiscale: bool = True,
        **kwargs: Any,
    ) -> None:
        self.voxel_size = voxel_size
        self.icp_threshold = icp_threshold
        self.downsample = downsample
        self.icp_method = icp_method
        self.enable_smoothing = enable_smoothing
        self.enable_validation = enable_validation
        self.enable_multiscale = enable_multiscale
        
        # Stability parameters
        self.min_points = STABLE_CONFIG['min_points']
        self.min_scene_volume = STABLE_CONFIG['min_scene_volume']
        self.max_velocity_threshold = STABLE_CONFIG['max_velocity_threshold']
        self.max_angular_velocity_threshold = STABLE_CONFIG['max_angular_velocity_threshold']
        self.smoothing_window = STABLE_CONFIG['smoothing_window']
        self.min_fitness = STABLE_CONFIG['min_fitness']
        self.max_rmse_multiplier = STABLE_CONFIG['max_rmse_multiplier']
        self.min_overlap_points = STABLE_CONFIG['min_overlap_points']
        
        self.index = 0
        self.current_pose = np.eye(4)
        self.trajectory: List[np.ndarray] = [np.eye(4)]
        self.pose_history = deque(maxlen=self.smoothing_window)
        self.velocity_history = deque(maxlen=5)
        self.previous_pcd: Optional[o3d.geometry.PointCloud] = None
        self.is_initialized = False
        self.failed_registrations = 0
        self.max_consecutive_failures = 5

    def _ensure_stable_initialization(self, pcd: o3d.geometry.PointCloud) -> bool:
        """Ensure sufficient point density and scene volume for stable tracking."""
        if len(pcd.points) < self.min_points:
            logger.warning(f"Insufficient points for stable tracking: {len(pcd.points)} < {self.min_points}")
            return False
        
        # Check point distribution quality
        bbox = pcd.get_axis_aligned_bounding_box()
        volume = bbox.volume()
        if volume < self.min_scene_volume:
            logger.warning(f"Scene too small for stable tracking: {volume} < {self.min_scene_volume}")
            return False
        
        return True

    def _preprocess_robust(self, pcd: o3d.geometry.PointCloud) -> Optional[o3d.geometry.PointCloud]:
        """Robust preprocessing with outlier removal and quality checks."""
        if pcd is None or len(pcd.points) == 0:
            return None
        
        try:
            # Statistical outlier removal
            pcd_clean, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
            
            # Remove points too far from origin (likely noise)
            if len(pcd_clean.points) > 0:
                points = np.asarray(pcd_clean.points)
                distances = np.linalg.norm(points, axis=1)
                valid_mask = distances < 3.0  # Adjust based on your setup
                if np.sum(valid_mask) > 0:
                    pcd_clean = pcd_clean.select_by_index(np.where(valid_mask)[0])
            
            # Voxel downsampling
            if self.downsample and len(pcd_clean.points) > 0:
                pcd_clean = pcd_clean.voxel_down_sample(self.voxel_size)
            
            # Ensure minimum point count
            if len(pcd_clean.points) < self.min_points:
                logger.warning(f"Low point count after preprocessing: {len(pcd_clean.points)}")
                return None
            
            # Normal estimation with robust parameters
            pcd_clean.estimate_normals(
                search_param=o3d.geometry.KDTreeSearchParamHybrid(
                    radius=self.voxel_size * 3.0, max_nn=50
                )
            )
            
            # Orient normals consistently
            pcd_clean.orient_normals_consistent_tangent_plane(k=10)
            
            return pcd_clean
            
        except Exception as e:
            logger.error(f"Preprocessing failed: {e}")
            return None

    def _register_pair_multiscale(
        self,
        source: o3d.geometry.PointCloud,
        target: o3d.geometry.PointCloud,
        init: np.ndarray | None = None,
    ) -> Tuple[np.ndarray, float, float, o3d.geometry.PointCloud, o3d.geometry.PointCloud]:
        """Perform multi-scale ICP for better convergence."""
        
        if (source is None or target is None or 
            len(source.points) == 0 or len(target.points) == 0):
            logger.warning("Source or target point cloud is empty.")
            return np.eye(4), 0.0, 0.0, source, target
        
        # Store original clouds
        source_orig = o3d.geometry.PointCloud(source)
        target_orig = o3d.geometry.PointCloud(target)
        # write point clouds to disk for debugging
        if self.index % 1 == 0:  # Save every iteration
            o3d.io.write_point_cloud(f"tracker/data/source_{self.index}.pcd", source_orig)
            o3d.io.write_point_cloud(f"tracker/data/target_{self.index}.pcd", target_orig)


        # source = source.translate(-source.get_center())
        # target = target.translate(-target.get_center())
        # current_transform = init if init is not None else np.eye(4)
        # if self.enable_multiscale:
        #     # Multi-scale registration: coarse to fine
        #     scales = [self.voxel_size * 4, self.voxel_size * 2, self.voxel_size]
            
        #     for i, scale in enumerate(scales):
        #         try:
        #             # Downsample for current scale
        #             source_scaled = source.voxel_down_sample(scale)
        #             target_scaled = target.voxel_down_sample(scale)
                    
        #             # Estimate normals for each scale
        #             source_scaled.estimate_normals(
        #                 search_param=o3d.geometry.KDTreeSearchParamHybrid(
        #                     radius=scale * 2.0, max_nn=30
        #                 )
        #             )
        #             target_scaled.estimate_normals(
        #                 search_param=o3d.geometry.KDTreeSearchParamHybrid(
        #                     radius=scale * 2.0, max_nn=30
        #                 )
        #             )
                    
        #             # Adjust threshold for current scale
        #             threshold = scale * 2 if i < len(scales) - 1 else self.icp_threshold
                    
        #             # Perform registration
        #             reg = o3d.pipelines.registration.registration_icp(
        #                 source_scaled, 
        #                 target_scaled,
        #                 threshold,
        #                 current_transform,
        #                 self.icp_method,
        #                 o3d.pipelines.registration.ICPConvergenceCriteria(
        #                     relative_fitness=STABLE_CONFIG['relative_fitness'],
        #                     relative_rmse=STABLE_CONFIG['relative_rmse'],
        #                     max_iteration=STABLE_CONFIG['max_iteration']
        #                 )
        #             )
        #             current_transform = reg.transformation
        #         except Exception as e:
        #             logger.warning(f"Multi-scale registration failed at scale {scale}: {e}")
        #             continue
        # else:
        #     # Single-scale registration
        #     try:
        #         reg = o3d.pipelines.registration.registration_icp(
        #             source_orig,
        #             target_orig,
        #             self.icp_threshold,
        #             current_transform,
        #             self.icp_method,
        #             o3d.pipelines.registration.ICPConvergenceCriteria(
        #                 relative_fitness=STABLE_CONFIG['relative_fitness'],
        #                 relative_rmse=STABLE_CONFIG['relative_rmse'],
        #                 max_iteration=STABLE_CONFIG['max_iteration']
        #             )
        #         )
        #         current_transform = reg.transformation
        #     except Exception as e:
        #         logger.error(f"Single-scale registration failed: {e}")
        #         return np.eye(4), 0.0, 0.0, source_orig, target_orig
        
        self.index += 1
        # # Get the original centers
        # source_center = source_orig.get_center()
        # target_center = target_orig.get_center()

        # # Adjust the ICP transform from centered coordinates to original coordinates
        # realigned_transform = np.eye(4)
        # realigned_transform[:3, :3] = current_transform[:3, :3]  # rotation
        # realigned_transform[:3, 3] = (
        #     current_transform[:3, 3] 
        #     + target_center 
        #     - current_transform[:3, :3] @ source_center)
        return np.eye(4), 0.0, 0.0, source_orig, target_orig
        # return realigned_transform, reg.fitness, reg.inlier_rmse, source_orig, target_orig

    def _assess_registration_quality(
        self, 
        fitness: float, 
        rmse: float, 
        source_size: int, 
        target_size: int,
        strategy_name: str
    ) -> bool:
        """Assess if registration result is trustworthy."""
        
        # Minimum fitness threshold
        if fitness < self.min_fitness:
            logger.warning(f"Low registration fitness: {fitness} < {self.min_fitness} for {strategy_name}")
            return False
        
        # RMSE should be reasonable
        max_rmse = self.icp_threshold * self.max_rmse_multiplier
        if rmse > max_rmse:
            logger.warning(f"High registration RMSE: {rmse} > {max_rmse} for {strategy_name}")
            return False
        
        # Sufficient overlap
        min_overlap = min(source_size, target_size) * fitness
        if min_overlap < self.min_overlap_points:
            logger.warning(f"Insufficient point overlap: {min_overlap} < {self.min_overlap_points} for {strategy_name}")
            return False
            
        return True

    def _validate_pose_change(self, new_pose: np.ndarray) -> bool:
        """Check if pose change is physically plausible."""
        if not self.enable_validation or len(self.trajectory) < 2:
            return True
            
        prev_pose = self.trajectory[-1]
        
        # Translation velocity check
        translation_diff = np.linalg.norm(new_pose[:3, 3] - prev_pose[:3, 3])
        if translation_diff > self.max_velocity_threshold:
            logger.warning(f"Large translation jump detected: {translation_diff:.4f} > {self.max_velocity_threshold}")
            return False
        
        # Rotation velocity check  
        try:
            R_diff = new_pose[:3, :3] @ prev_pose[:3, :3].T
            trace_val = np.clip((np.trace(R_diff) - 1) / 2, -1, 1)
            angle_diff = np.arccos(trace_val)
            if angle_diff > self.max_angular_velocity_threshold:
                logger.warning(f"Large rotation jump detected: {angle_diff:.4f} > {self.max_angular_velocity_threshold}")
                return False
        except Exception as e:
            logger.warning(f"Rotation validation failed: {e}")
            return False
            
        return True

    def _smooth_pose(self, raw_pose: np.ndarray) -> np.ndarray:
        """Apply temporal smoothing to pose estimates."""
        if not self.enable_smoothing or len(self.trajectory) < 2:
            return raw_pose
            
        try:
            # Exponential moving average for translation
            alpha = 0.3
            prev_pose = self.trajectory[-1]
            smoothed_translation = alpha * raw_pose[:3, 3] + (1-alpha) * prev_pose[:3, 3]
            
            # SLERP for rotation smoothing
            r_prev = Rotation.from_matrix(prev_pose[:3, :3])
            r_curr = Rotation.from_matrix(raw_pose[:3, :3])
            
            # Interpolate between previous and current rotation
            slerp = Slerp([0, 1], Rotation.concatenate([r_prev, r_curr]))
            r_smooth = slerp(alpha)
            
            smoothed_pose = np.eye(4)
            smoothed_pose[:3, :3] = r_smooth.as_matrix()
            smoothed_pose[:3, 3] = smoothed_translation
            
            return smoothed_pose
            
        except Exception as e:
            logger.warning(f"Pose smoothing failed: {e}")
            return raw_pose

    def _predict_next_pose(self) -> np.ndarray:
        """Predict next pose based on motion history."""
        if len(self.trajectory) < 3:
            return self.current_pose
        
        try:
            # Simple linear prediction based on recent motion
            recent_poses = self.trajectory[-3:]
            
            # Calculate velocity
            v1 = recent_poses[-1][:3, 3] - recent_poses[-2][:3, 3]
            v2 = recent_poses[-2][:3, 3] - recent_poses[-3][:3, 3]
            avg_velocity = (v1 + v2) / 2
            
            # Predict next position
            predicted_pose = self.current_pose.copy()
            predicted_pose[:3, 3] += avg_velocity
            
            return predicted_pose
            
        except Exception as e:
            logger.warning(f"Pose prediction failed: {e}")
            return self.current_pose

    def update(self, pcd_robot: o3d.geometry.PointCloud) -> np.ndarray:
        """Update pose with enhanced stability features."""
        pass  # To be implemented by subclasses

    def reset(self) -> None:
        """Reset tracker state."""
        self.__init__(
            voxel_size=self.voxel_size,
            icp_threshold=self.icp_threshold,
            downsample=self.downsample,
            icp_method=self.icp_method,
            enable_smoothing=self.enable_smoothing,
            enable_validation=self.enable_validation,
            enable_multiscale=self.enable_multiscale,
        )


class StaticTargetPoseTracker(OnlinePoseTracker):
    """Enhanced static target tracker with all stability improvements."""

    def __init__(
        self,
        target: o3d.geometry.TriangleMesh | o3d.geometry.PointCloud,
        *,
        sample_points: int = 800000,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        
        # Process target geometry
        if isinstance(target, o3d.geometry.TriangleMesh):
            target = target.sample_points_uniformly(sample_points)
        
        self.target_pcd_raw = target
        
        # Robust preprocessing of target
        self.target_pcd = self._preprocess_robust(self.target_pcd_raw)
        if self.target_pcd is None:
            logger.error("Failed to preprocess target point cloud")
            self.target_pcd = self.target_pcd_raw
        
        # rotate target pcd 180 degrees around y-axis
        rot_transform = np.eye(4)
        rot_transform[:3, :3] = [
            [-1, 0, 0],
            [0, 1, 0],
            [0, 0, -1]
        ]
        self.target_pcd.transform(rot_transform)
        
        # Ensure target has normals
        if not self.target_pcd.has_normals():
            self.target_pcd.estimate_normals(
                search_param=o3d.geometry.KDTreeSearchParamHybrid(
                    radius=self.voxel_size * 2.0, max_nn=30
                )
            )

    def update_with_fallback(self, pcd_robot: o3d.geometry.PointCloud) -> Tuple[np.ndarray, o3d.geometry.PointCloud, o3d.geometry.PointCloud]:
        """Update with multiple fallback strategies for maximum stability."""
        
        # Robust preprocessing
        src = self._preprocess_robust(pcd_robot)
        if src is None:
            logger.warning("Preprocessing failed, using previous pose")
            self.failed_registrations += 1
            return self.current_pose, pcd_robot, self.target_pcd
        
        # Check initialization requirements
        if not self._ensure_stable_initialization(src):
            logger.warning("Initialization requirements not met, using previous pose")
            return self.current_pose, src, self.target_pcd

        # Try multiple initialization strategies
        init_strategies = {
            "Identity": np.eye(4),
            # "Previous Pose": self.current_pose,
            # "Motion Model Prediction": self._predict_next_pose(),
        }
        
        best_result = None
        best_fitness = 0
        
        for strategy_name, init in init_strategies.items():
            try:
                T, fitness, rmse, source, target = self._register_pair_multiscale(
                    src, self.target_pcd, init
                )
                
                # Assess quality
                quality_ok = self._assess_registration_quality(
                    fitness, rmse, len(src.points), len(self.target_pcd.points), strategy_name
                )
                
                if quality_ok and fitness > best_fitness:
                    best_result = (T, fitness, rmse, source, target)
                    best_fitness = fitness
                    logger.debug(f"Good registration with strategy '{strategy_name}': fitness={fitness:.3f}, rmse={rmse:.4f}")
                
            except Exception as e:
                logger.warning(f"Registration failed with strategy '{strategy_name}': {e}")
            continue
        
        # Handle registration failure
        if best_result is None:
            logger.error("All registration attempts failed")
            self.failed_registrations += 1
            
            if self.failed_registrations > self.max_consecutive_failures:
                logger.error("Too many consecutive failures, resetting pose to identity")
                self.current_pose = np.eye(4)
                self.failed_registrations = 0
            
            return self.current_pose, src, self.target_pcd
        
        # Process successful registration
        T, fitness, rmse, source, target = best_result
        candidate_pose = np.linalg.inv(T)  # Target pose in robot frame
        
        # Validate and smooth the pose
        if self._validate_pose_change(candidate_pose):
            if self.enable_smoothing:
                self.current_pose = self._smooth_pose(candidate_pose)
            else:
                self.current_pose = candidate_pose
            self.failed_registrations = 0  # Reset failure counter
        else:
            logger.warning("Pose change validation failed, using previous pose")
            self.failed_registrations += 1

        # Update trajectory
        self.trajectory.append(self.current_pose.copy())
        self.is_initialized = True

        quality_metrics = {
            'success': self.failed_registrations == 0,
            'fitness': fitness,
            'rmse': rmse,
            'failed_registrations': self.failed_registrations,
            'source_points': len(source.points),
            'target_points': len(target.points)
        }

        return self.current_pose, source, target, quality_metrics

    def update(self, pcd_robot: o3d.geometry.PointCloud) -> Tuple[np.ndarray, o3d.geometry.PointCloud, o3d.geometry.PointCloud]:
        """Standard update method - calls the enhanced version."""
        return self.update_with_fallback(pcd_robot)