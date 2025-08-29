# python dependencies
import os
import queue
import signal
import sys
import threading
import cv2
import numpy as np
from omegaconf import OmegaConf
from scipy.spatial.transform import Rotation as R
import time
from typing import List, Optional, Dict, Tuple
import open3d as o3d
import torch

# repository dependencies
from RoMa_session.RoMa_session import RoMaSession, norm_to_px
from cotracker_session.cotracker_session import CoTrackerSession
from clients.rpc_client import RPCClient
from camera.realsense_camera import RealSenseCamera
from camera.orbbec_camera import OrbbecCamera
from tracker.OnlineObjectReconstructor import OnlineObjectReconstructor
from tracker.Onlineo3d_viewer import ContinuousO3DViewer
from tracker.utils import make_o3d_intrinsics
from sam.src.sam2_class import SAM2Segmentator

# device libraries
from digit_interface import Digit

# add at top of file with other imports
from tracker.reference_index_picker import pick_reference_indices_on_geometry

def render_geometry_from_camera(geom,
                                K, width, height,
                                T_cam_world,
                                background=(1, 1, 1, 1)):
    """
    Renders color+depth of `geom` from a pinhole camera defined by intrinsics K and extrinsics T_cam_world.
    Returns: color (H,W,3 uint8 BGR), depth (H,W float32, meters)
    """
    # Offscreen renderer
    renderer = o3d.visualization.rendering.OffscreenRenderer(width, height)
    scene = renderer.scene
    # convert background to a 4,1 np nd array
    background = np.array(background, dtype=float).reshape(4, 1)
    scene.set_background(color=background)
    # Lighting/material
    mtl = o3d.visualization.rendering.MaterialRecord()
    mtl.shader = "defaultUnlit"

    # Ensure geometry is in a scene geometry type
    if isinstance(geom, o3d.geometry.PointCloud):
        # For point clouds, set a point size so it renders densely
        mtl.point_size = 4.0
        # color material black 
        mtl.base_color = (0, 0, 0, 1)
        scene.add_geometry("target", geom, mtl)
    elif isinstance(geom, o3d.geometry.TriangleMesh):
        if not geom.has_vertex_normals():
            geom.compute_vertex_normals()
        scene.add_geometry("target", geom, mtl)
    else:
        raise TypeError("Unsupported geometry type for rendering.")

    fx, fy, cx, cy = K
    intrinsics = o3d.camera.PinholeCameraIntrinsic()
    intrinsics.set_intrinsics(width, height, fx, fy, cx, cy)

    # Open3D expects camera in world coordinates; provide its pose
    cam = o3d.camera.PinholeCameraParameters()
    cam.intrinsic = intrinsics
    cam.extrinsic = np.linalg.inv(T_cam_world)  # Open3D uses world→cam extrinsic
    renderer.setup_camera(cam.intrinsic, cam.extrinsic)

    # Render
    color_o3d = renderer.render_to_image()
    depth_o3d = renderer.render_to_depth_image(z_in_view_space=True)  # meters in world units

    color = np.asarray(color_o3d)[:, :, ::-1].copy()  # to BGR for OpenCV
    depth = np.asarray(depth_o3d).astype(np.float32)

    return color, depth

def pick_pixels_with_opencv(color_bgr, window_name="Pick target points: click to add, 'u' undo, 'q' done, 'c' clear"):
    """
    Shows the color image and lets the user pick pixels.
    Returns: list of (u, v) integer pixel coords.
    """
    picks = []
    disp = color_bgr.copy()

    def redraw():
        vis = color_bgr.copy()
        for i, (u, v) in enumerate(picks):
            cv2.circle(vis, (u, v), 4, (0, 0, 255), -1)
            cv2.putText(vis, f"{i}", (u+5, v-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 2, cv2.LINE_AA)
            cv2.putText(vis, f"{i}", (u+5, v-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1, cv2.LINE_AA)
        return vis

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            picks.append((x, y))

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_EXPANDED)
    cv2.setMouseCallback(window_name, on_mouse)

    while True:
        vis = redraw()
        cv2.imshow(window_name, vis)
        key = cv2.waitKey(30) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('u'):
            if picks:
                picks.pop()
        elif key == ord('c'):
            picks.clear()

    cv2.destroyWindow(window_name)
    return picks

def backproject_pixels_to_3d(pixels, depth, K, T_cam_world):
    """
    Given pixel coords and depth image, backproject to 3D world coordinates.
    Skips pixels with invalid depth (0 or NaN); returns list with None for invalids.
    """
    fx, fy, cx, cy = K
    pts_world = []
    for (u, v) in pixels:
        if v < 0 or v >= depth.shape[0] or u < 0 or u >= depth.shape[1]:
            pts_world.append(None); continue
        z = float(depth[v, u])
        if not np.isfinite(z) or z <= 0:
            pts_world.append(None); continue
        x = (u - cx) * z / fx # Convert to meters
        y = (v - cy) * z / fy # Convert to meters
        pt_cam = np.array([x, y, z, 1.0])
        pt_world = T_cam_world @ pt_cam
        pts_world.append(pt_world[:3])
    return pts_world

def map_points_to_pcd_indices(pts_world, pcd, radius=None):
    """
    For each 3D world point, find nearest index in point cloud.
    Optionally enforce a radius (meters) to reject far matches -> returns None in that case.
    """
    # Build KD-tree
    pcd_tree = o3d.geometry.KDTreeFlann(pcd)
    indices = []
    pcd_points = np.asarray(pcd.points)
    for pt in pts_world:
        if pt is None:
            indices.append(None); continue
        pt = np.asarray(pt, dtype=np.float64)
        [k, idx, dist2] = pcd_tree.search_knn_vector_3d(pt, 1)
        if k == 0:
            indices.append(None); continue
        if radius is not None and np.sqrt(dist2[0]) > radius:
            indices.append(None); continue
        indices.append(idx[0])
    return indices

def pick_reference_indices_on_image_from_camera(target_pcd,
                                                K, width, height,
                                                T_cam_world,
                                                match_radius=None):
    """
    Convenience wrapper: render -> pick pixels -> backproject -> nearest index on PCD.
    Returns: np.ndarray of selected indices (ints). Invalid picks are dropped with a warning.
    """
    color, depth = render_geometry_from_camera(target_pcd, K, width, height, T_cam_world)
    pixels = pick_pixels_with_opencv(color)
    pts_world = backproject_pixels_to_3d(pixels, depth, K, T_cam_world)
    idxs = map_points_to_pcd_indices(pts_world, target_pcd, radius=match_radius)

    # Filter invalids
    valid = [i for i in idxs if i is not None]
    if len(valid) < len(idxs):
        print(f"Warning: {len(idxs) - len(valid)} picks were invalid (no depth / no nearby 3D point).")
    if not valid:
        return np.array([], dtype=np.int64)
    return np.array(valid, dtype=np.int64)

class RobotInteractiveController:
    """
    Interactive robot controller with camera visualization, optional recording, and SAM2 segmentation.
    Uses OpenCV for display - works well over SSH X forwarding.

    Features:
    - Real-time camera feed with depth sensing (Orbbec + dual RealSense)
    - Interactive robot control via keyboard and mouse
    - Optional data recording for later analysis
    - Dual digit sensor integration
    - Multi-camera support with synchronized display
    - SAM2 object segmentation with point prompts
    """

    def __init__(
        self,
        cfg_path: str = None,
        robot_url: str = "http://172.29.4.15:8000/RPC2",
        digit_serials: Tuple[str, str] = ("D20866", "D20955"),
        enable_recording: bool = False,
        window_size: Tuple[int, int] = (1920, 1080),
        enable_realsense: bool = True,
        enable_orbbec: bool = True,
        enable_sam2: bool = True,
        sam2_model_cfg: str = "sam2.1_hiera_l.yaml",
        sam2_checkpoint: str = None,
        enable_force_controller: bool = False,
        enable_pose_tracker: bool = False,
        enable_online_reconstruction: bool = True,
        gt_mesh_path: str = None,
    ):
        """
        Initialize the robot controller.

        Args:
            robot_url: URL for the robot RPC server
            digit_serials: Tuple of serial numbers for the two digit sensors
            enable_recording: Whether to record data during operation
            window_size: Size of the display window (width, height)
            enable_realsense: Whether to enable RealSense cameras
            enable_orbbec: Whether to enable Orbbec camera
            enable_sam2: Whether to enable SAM2 segmentation
            sam2_model_cfg: SAM2 model configuration file
            sam2_checkpoint: Path to SAM2 checkpoint
        """
        self.cfg = OmegaConf.load(cfg_path) if cfg_path else OmegaConf.create()

        # feature toggles
        self.enable_pose_tracker = enable_pose_tracker
        self.enable_recording = enable_recording
        self.enable_realsense = enable_realsense
        self.enable_orbbec = enable_orbbec
        self.enable_sam2 = enable_sam2
        self.enable_force_controller = enable_force_controller
        self.enable_online_reconstruction = enable_online_reconstruction

        # devices configurations
        self.robot_url = robot_url
        self.digit_serials = digit_serials
        self.camera_extrinsics: Dict[str, np.ndarray] = {}

        # algorithms and models
        self.sam2_model_cfg = sam2_model_cfg
        self.sam2_checkpoint = sam2_checkpoint
        self.sam2_segmentators: Dict[str, SAM2Segmentator] = {}
        self.sam2_streaming_started: Dict[str, bool] = {}  # Track streaming state per camera

        self._force_queue = queue.Queue() # sparsh force estimation
        self._force_thread = None
        self._force_running = False
        self.force_controller = None

        self.gt_mesh_path = gt_mesh_path # 3D object pose tracking
        self.pose_reconstructor: Optional[OnlineObjectReconstructor] = None
        self.threed_object_poses: Dict[str, np.ndarray] = {}  # Store poses for each camera

        # devices
        self.robot: Optional[RPCClient] = None
        self.digit_sensors: Dict[str, Digit] = {}
        self.realsense_cameras: Dict[str, RealSenseCamera] = {}
        self.orbbec_camera: Optional[OrbbecCamera] = None

        # State variables
        self.depth_data: Optional[np.ndarray] = None
        self.gripper_state: bool = True
        self.running: bool = False
        self.current_color_image: Optional[np.ndarray] = None
        self.active_camera: str = "orbbec"  # Default active camera for mouse control
        
        # Segmentation state
        self.segmentation_mode: bool = False
        self.show_segmentation: bool = False
        self.prompt_points: Dict[str, List[Tuple[int, int]]] = {}  # Points for SAM2 segmentation
        self.mask_centroid: Optional[Tuple[int, int]] = None  # Centroid of the segmentation mask

        # --- CoTracker state ---
        self.cotracker_device = (
            "cuda" if torch.cuda.is_available() else
            "mps" if torch.backends.mps.is_available() else
            "cpu"
        )
        self.cotracker_key_window = "Click points (ENTER=start, BACKSPACE=undo)"
        self.cotracker_checkpoint: str | None = None # set via config or None => torch.hub
        self.cotracker : CoTrackerSession | None = None
        self.tracking_mode: bool = False            # toggle with 'c'
        self.display_image_tracker: Optional[np.ndarray] = None
        self.tracker_active: bool = False           # running/pause
        self.object_observation_keypoints: List[List[Tuple[int, int]]] = []  # Store raw correspondences from CoTracker

        # --- RoMa (pairwise) state ---
        self.roma: RoMaSession | None = None
        self.roma_imgA_src: Optional[str] = None   # "orbbec" | "rs_D435" | "rs_D405"
        self.roma_imgB_src: Optional[str] = None
        self.roma_queries_px: Optional[List[Tuple[int,int]]] = None
        self.roma_certainty_thresh: float = 0.3
        self.roma_window_title: str = "RoMa A|B Matches (q/ESC to close)"
        self.roma_viz: Optional[np.ndarray] = None

        
        # 3D tracking
        self.target_ref_indices: Optional[np.ndarray] = None


        # Camera images storage
        self.camera_images: Dict[str, np.ndarray] = {}
        self.camera_depth_data: Dict[str, np.ndarray] = {}
        self.camera_depth_data_scale: Dict[str, float] = {}

        # Visualization windows
        self.window_size = window_size
        self.main_window = "Robot Interactive Controller"
        self.depth_window = "Depth View"
        self.segmentation_window = "Segmentation View"
        self.realsense_windows = {
            "rs_D435": "RealSense Camera 1",
            "rs_D405": "RealSense Camera 2",
        }

        # Recording data
        self.recordings = (
            {
                "timestamps": [],
                "robot_poses": [],
                "gripper_widths": [],
                "digit1_frames": [],
                "digit2_frames": [],
                "orbbec_color_images": [],
                "orbbec_depth_data": [],
                "rsD435_color_images": [],
                "rsD405_color_images": [],
                "rsD435_depth_data": [],
                "rsD405_depth_data": [],
                "rsD435_depth_scale": [],
                "rsD405_depth_scale": [],
                "gripper_state": [],
                "active_camera": [],
                "segmentation_masks": [],  # New: store segmentation masks
                "segmentation_points": [],  # New: store segmentation points
                "metadata": {},
            }
            if enable_recording
            else None
        )

        # Control instructions overlay
        self.instructions = [
            "Controls:",
            "W A S D / Q Z - Move X/Y/Z axes",
            "I J K L / U O - Rotate around axes",
            "T/R - Open/Close gripper",
            "B/N - Gripper open/close commands",
            "G/H - Enable/Disable guiding mode",
            "1/2/3 - Switch active camera (Orbbec/RS1/RS2)",
            "ESC - Home robot",
            "Mouse click - Move to clicked point/ Segment object",
            "V - Toggle segmentation mode",
            "X - Toggle segmentation overlay",
            "Press 'e' to quit",
        ]

        # Setup signal handler
        signal.signal(signal.SIGINT, self._signal_handler)

    def initialize(self, sparsh_cfg) -> bool:
        """
        Initialize all components of the system.

        Returns:
            True if initialization successful, False otherwise
        """
        try:
            # Initialize robot connection
            print("Connecting to robot...")
            self.robot = RPCClient(self.robot_url)

            # Initialize cameras
            self._load_camera_extrinsics()
            if self.enable_orbbec:
                print("Setting up Orbbec camera pipeline...")
                while True:
                    try:
                        self.orbbec_camera = OrbbecCamera()
                        self.orbbec_camera.initialize_stream(enable_sync=True)
                        break
                    except Exception as e:
                        print(f"Error setting up Orbbec camera pipeline: {e}")
                        continue
            if self.enable_realsense:
                print("Initializing RealSense cameras...")
                for name, serial in self.cfg.REALSENSE_SERIALS.items():
                    try:
                        rs_camera = RealSenseCamera()
                        rs_camera.initialize_stream(serial,self.cfg.realsense_cfg)
                        self.realsense_cameras[name] = rs_camera
                        print(
                            f"RealSense camera {name} ({serial}) initialized successfully"
                        )
                        # get camera intrinsics
                        intrinsics = rs_camera.get_intrinsics()
                        print(f"Intrinsics for {name}: {intrinsics}")
                        self.cfg.CAMERA_INTRINSICS[name] = {
                            "fx": intrinsics["fx"],
                            "fy": intrinsics["fy"],
                            "cx": intrinsics["ppx"],
                            "cy": intrinsics["ppy"],
                        }
                        
                    except Exception as e:
                        print(
                            f"Warning: Failed to initialize RealSense camera {name} ({serial}): {e}"
                        )

            # Initialize digit sensors
            print("Initializing digit sensors...")
            for i, serial in enumerate(self.digit_serials):
                try:
                    digit = Digit(serial)
                    digit.connect()
                    self.digit_sensors[f"digit_{i+1}"] = digit
                    print(f"Digit sensor {i+1} ({serial}) connected successfully")
                except Exception as e:
                    print(f"Warning: Failed to initialize digit sensor {serial}: {e}")

            # Initialize sam2 models
            if self.enable_sam2:
                from sam.src.sam2_class import SAM2Segmentator
                cam_list = []
                if self.enable_orbbec:
                    cam_list.append('orbbec')
                if self.enable_realsense:
                    cam_list.extend(self.realsense_cameras.keys())

                for cam in cam_list:
                    seg = SAM2Segmentator(model_cfg=self.sam2_model_cfg,
                                        checkpoint_path=self.sam2_checkpoint)
                    self.sam2_segmentators[cam] = seg
                    print(f"SAM2 segmentation initialized for camera: {cam}")

            # Initialize visualization windows
            print("Initializing display windows...")
            self._initialize_opencv_windows()
            if self.enable_online_reconstruction:
                self.viewer = ContinuousO3DViewer()
            else:
                self.viewer = None

            # Initialize 3D object pose tracker
            if self.enable_pose_tracker: 
                # Load the full CAD model
                gt_mesh = o3d.io.read_triangle_mesh(self.gt_mesh_path)
                vertices = np.asarray(gt_mesh.vertices)
                vertices /= 1000.0  # Convert from mm to meters
                # vertices *= 0.2     # Scale down to 20% of original size
                gt_mesh.vertices = o3d.utility.Vector3dVector(vertices)
                gt_mesh.compute_vertex_normals()

                # Build Open3D intrinsics for the active camera
                cam_int = self.cfg.CAMERA_INTRINSICS[self.active_camera]
                width, height = self.window_size[self.active_camera]
                intrinsics = make_o3d_intrinsics(
                    cam_int["fx"], cam_int["fy"], cam_int["cx"], cam_int["cy"],
                    width, height
                )
                # Get the camera-to-robot transformation
                cam2robot = self.camera_extrinsics[self.active_camera]
                # Instantiate the pose tracker
                self.pose_reconstructor = OnlineObjectReconstructor(
                    intrinsics, cam2robot, gt_geom=gt_mesh, viewer=self.viewer,
                )
                print("Pose tracker initialized successfully")

            from sparsh.scripts.digit_force_estimation import demo  # Initialize sparsh-based force controller
            if self.enable_force_controller:
                force_controller_parameters = {
                    "kp_slow": 0.005,
                    "kp_fast": 8,
                    "kd": 0.001,
                    "target_normal_max": 1 * (0.062 + 0.0045),
                    "target_shear_mean": 1 * (0.03 + 0.0045),
                    "target_shear_max": 1 * (0.25 + 0.03),
                    "delta_error_threshold": 0.005,
                    "delta_shear_error_threshold": 0.03,
                    "error_threshold": 0.003,
                }
                self.force_controller = demo(
                    sparsh_cfg,
                    self.robot,
                    [self.digit_sensors["digit_1"], self.digit_sensors["digit_2"]],
                    force_controller_parameters,
                    run_model=False,
                )
            
            self.cotracker = CoTrackerSession(
            checkpoint=self.cotracker_checkpoint,
            device=self.cotracker_device,
            step=self.cfg.cotracker_cfg.step,
            click_window_title=self.cotracker_key_window,
            )

            # Pairwise RoMa matcher (for static A/B matching)
            self.roma = RoMaSession(
                device="cuda" if torch.cuda.is_available() else
                       "mps" if torch.backends.mps.is_available() else "cpu",
                coarse_res=560,
                upsample_W=1152,
                upsample_H=864,
                certainty_threshold=self.roma_certainty_thresh,
                click_window_title_A="RoMa: Click points in A (Enter=done, q/Esc=cancel)",
            )

            print("Initialization complete!")
            return True

        except Exception as e:
            print(f"Initialization failed: {e}")
            return False

    def _load_camera_extrinsics(self):
        """Load camera extrinsics matrices from files."""
        # Load RealSense extrinsics
        for camera_name, path in self.cfg.CAMERA_EXTRINSICS_PATHS.items():
            try:
                if os.path.exists(path):
                    extrinsics = np.load(path)
                    self.camera_extrinsics[camera_name] = extrinsics
                    print(f"Loaded extrinsics for {camera_name}")
                    print(extrinsics)
                else:
                    print(
                        f"Warning: Extrinsics file not found for {camera_name}: {path}"
                    )
                    # Use identity matrix as fallback
                    self.camera_extrinsics[camera_name] = np.eye(4)
            except Exception as e:
                print(f"Error loading extrinsics for {camera_name}: {e}")
                self.camera_extrinsics[camera_name] = np.eye(4)

    def run(self, sparsh_cfg):
        """
        Main execution loop.
        """
        if not self.initialize(sparsh_cfg):
            print("Failed to initialize system")
            return

        self.running = True
        print("Starting main loop...")
        self._print_instructions()

        try:
            while self.running:
                # Process frames from all cameras
                self._process_all_frames()

                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                if key != 255:  # A key was pressed
                    if not self._handle_keyboard_input(key):
                        break

        except KeyboardInterrupt:
            print("\nInterrupted by user")
        finally:
            self.cleanup()

    def _process_all_frames(self):
        """Process frames from all active cameras."""
        # Process Orbbec camera
        if self.enable_orbbec:
            color_image, depth_data, orbbec_scale = self.orbbec_camera.get_aligned_rgbd() #TODO: use orbbec_scale
            if color_image is not None:
                self.camera_images["orbbec"] = color_image
                self.camera_depth_data["orbbec"] = depth_data

                # Update main display if Orbbec is active camera
                if self.active_camera == "orbbec":
                    self.depth_data = depth_data
                    self.current_color_image = color_image.copy()

        # Process RealSense cameras
        if self.enable_realsense:
            for name, rs_camera in self.realsense_cameras.items():
                for i in range(20):
                    try:
                        image, depth, scale = rs_camera.get_aligned_rgbd()
                        if image is not None and depth is not None:
                            self.camera_images[name] = image
                            self.camera_depth_data[name] = depth
                            self.camera_depth_data_scale[name] = scale

                            # Update main display if this RealSense is active camera
                            if self.active_camera == name:
                                self.current_color_image = image.copy()
                                # RealSense doesn't provide depth in this setup
                                self.depth_data = self.camera_depth_data[name]
                            break
                    except Exception as e:
                        print(f"Error getting image from {name}: {e}")
                        continue

        # Create and display main view
        if self.current_color_image is not None:
            display_image = self._create_display_image(self.current_color_image)

        # Display depth visualization
        if self.depth_data is not None:
            depth_colormap = self._create_depth_colormap(self.depth_data)
            cv2.imshow(self.depth_window, depth_colormap)

        # store sam2 masks locally in the method
        masks: Dict[str, np.ndarray] = {}
        if self.enable_sam2:
            for cam, color in self.camera_images.items():
                seg = self.sam2_segmentators.get(cam)
                if seg and color is not None:
                    masks[cam] = seg.get_best_mask()
                        

        if self.enable_pose_tracker and self.pose_reconstructor:
            # Integrate each camera's RGB-D into the TSDF volume sequentially
            for cam, color in self.camera_images.items():
                depth = self.camera_depth_data.get(cam)
                if color is None or depth is None:
                    continue
                mask = masks.get(cam) #TODO
                cam2robot = self.camera_extrinsics.get(cam, np.eye(4))
                intr = make_o3d_intrinsics(
                    self.cfg.CAMERA_INTRINSICS[cam]["fx"],
                    self.cfg.CAMERA_INTRINSICS[cam]["fy"],
                    self.cfg.CAMERA_INTRINSICS[cam]["cx"],
                    self.cfg.CAMERA_INTRINSICS[cam]["cy"],
                    self.window_size[cam][0],
                    self.window_size[cam][1],
                )
                # Update the pose reconstructor with this camera's data
                if self.pose_reconstructor is not None:
                    self.pose_reconstructor.intr = intr
                    self.pose_reconstructor.cam2robot = cam2robot
                    self.pose_reconstructor.window_size = self.window_size[cam]
                if self.object_observation_keypoints is not None and len(self.object_observation_keypoints) > 0:
                    breakpoint()
                self.threed_object_poses[cam] = self.pose_reconstructor.update(color, depth, mask, self.object_observation_keypoints,
                                                      depth_scale=1/self.camera_depth_data_scale.get(cam, 1/1000.0))
                # print(f"Updated pose from {cam}:\n{self.threed_object_poses[cam]}") # TODO:: logging

        # --- CoTracker frame ingestion & step ---
        if self.tracking_mode and self.current_color_image is not None:
            # bind once
            if self.cotracker.bound_camera is None:
                self.cotracker.bound_camera = self.active_camera
            if self.active_camera == self.cotracker.bound_camera and self.cotracker.is_active:
                ret = self.cotracker.ingest_frame(self.current_color_image)
                if ret is not None:
                    pred_tracks, pred_visibility = ret  # what _process_step() returns
                    if pred_tracks is not None and len(pred_tracks) > 0:
                        # To NumPy once
                        tracks = pred_tracks[0].detach().cpu().numpy()         # (T, N, 2)
                        vis = (pred_visibility[0].detach().cpu().numpy()
                            if pred_visibility is not None else None)       # (T, N) or None

                        t_idx = tracks.shape[0] - 1
                        pts = tracks[t_idx]                                     # (N, 2) latest frame
                        # check if the points lie in the sam2 mask
                        for cam, mask in masks.items():
                            if cam == self.active_camera and mask is not None:
                                pts = pts[mask[pts[:, 1].astype(int), pts[:, 0].astype(int)]]
                                break

                        # Visibility mask (thresholded); if no vis, treat all as visible
                        if vis is None:
                            visibility_mask = np.ones((pts.shape[0],), dtype=bool)
                        else:
                            visibility_mask = vis[t_idx] > 0 # visibility is binary

                        # Object dtype with None where invisible (good for “missing” semantics)
                        out = np.empty(pts.shape, dtype=object)                 # (N, 2)
                        out[:] = None
                        out[visibility_mask] = pts[visibility_mask]

                        self.object_observation_keypoints = out
                         # --- overlay CoTracker tracks if running ---
                        self.display_image_tracker = self.cotracker.draw_overlays(display_image)

        # Display segmentation view
        if self.enable_sam2 and self.show_segmentation and self.sam2_segmentators[self.active_camera]:
            self._display_segmentation_view(self.threed_object_poses.get(self.active_camera))

        # Display individual camera feeds
        self._display_individual_camera_feeds()

        # Display digit frames
        self._display_digit_frames()

        # display only with cotracker frequency if it is initialized, otherwise display with the camera frequency
        if self.tracking_mode and self.cotracker.has_model:
            if self.display_image_tracker is not None:
                cv2.imshow(self.main_window, self.display_image_tracker)
        else:
            cv2.imshow(self.main_window, display_image)


        # Record data if enabled
        if self.enable_recording:
            self._record_frame()

    def _display_segmentation_view(self,pose=None):
        """Display streaming segmentation overlay in separate window."""
        if not self.sam2_segmentators[self.active_camera] or self.current_color_image is None:
            return

        # Only display overlay if streaming is active
        if hasattr(self, "sam2_streaming_started") and self.sam2_streaming_started.get(self.active_camera,False):
            overlay,mask_centroid = self.sam2_segmentators[self.active_camera].update_stream_frame(self.current_color_image, obj_id=1)
            self.mask_centroid = mask_centroid
            # overlay a 3d rgb axis if pose is provided on the 2D image
            overlay = self._overlay_3d_pose_on_image(pose,overlay)

        else:
            overlay = self.current_color_image.copy()

        if overlay is not None:
            cv2.imshow(self.segmentation_window, overlay)

    def _overlay_3d_pose_on_image(self, pose,overlay):
        if pose[0] is not None:
            axis_length = 0.1
            # Apply inverse of cam2robot on the pose
            cam2robot_inv = np.linalg.inv(self.camera_extrinsics[self.active_camera])
            pose_in_camera_frame = np.dot(cam2robot_inv, pose[0])
                # convert intr to OpenCV format from Open3D
            intr = self.cfg.CAMERA_INTRINSICS[self.active_camera]
                # OpenCV intrinsic matrix
            intr_cv = np.array([
                    [intr["fx"], 0, intr["cx"]],
                    [0, intr["fy"], intr["cy"]],
                    [0, 0, 1]
                ], dtype=float)
                # get rvec from pose_in_camera_frame
            rvec = R.from_matrix(pose_in_camera_frame[:3, :3]).as_rotvec()
            tvec = pose_in_camera_frame[:3, 3]
            overlay = cv2.drawFrameAxes(
                    overlay, 
                    intr_cv, 
                    np.zeros((4, 1)),  # Assuming no distortion
                    rvec,
                    tvec,
                    axis_length, 
                    3
                )
        return overlay


    def _display_individual_camera_feeds(self):
        """Display individual camera feeds in separate windows."""
        # Display RealSense cameras
        for name, window_name in self.realsense_windows.items():
            if name in self.camera_images:
                # Resize for display
                image = self.camera_images[name]
                display_image = cv2.resize(image, (640, 480))

                # Add active indicator
                if self.active_camera == name:
                    cv2.putText(
                        display_image,
                        "ACTIVE",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 0),
                        2,
                    )
                # convert to BGR for cv2 display
                display_image = cv2.cvtColor(display_image, cv2.COLOR_RGB2BGR)
                cv2.imshow(window_name, display_image)

    def _create_display_image(self, color_image: np.ndarray) -> np.ndarray:
        """Create display image with control instructions overlay."""
        display_image = color_image.copy()

        # Add semi-transparent overlay for instructions
        overlay = display_image.copy()
        cv2.rectangle(overlay, (10, 10), (450, 400), (0, 0, 0), -1)
        display_image = cv2.addWeighted(display_image, 0.8, overlay, 0.2, 0)

        # Add instruction text
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        color = (255, 255, 255)
        thickness = 1

        y_offset = 30
        for instruction in self.instructions:
            cv2.putText(
                display_image,
                instruction,
                (20, y_offset),
                font,
                font_scale,
                color,
                thickness,
            )
            y_offset += 25

        # Add current robot status
        try:
            pose = self.robot.call("get_pose_matrix")["pose_matrix"]
            gripper_width = self.robot.call("get_gripper_width")["gripper_width"]

            status_text = [
                f"Active Camera: {self.active_camera.upper()}",
                f"Robot Position: [{pose[0][3]:.3f}, {pose[1][3]:.3f}, {pose[2][3]:.3f}]",
                f"Gripper Width: {gripper_width:.3f}",
                f"Recording: {'ON' if self.enable_recording else 'OFF'}",
                f"Segmentation Mode: {'ON' if self.segmentation_mode else 'OFF'}",
                f"SAM2: {'Available' if (self.enable_sam2 and self.sam2_segmentators[self.active_camera]) else 'Unavailable'}",
            ]

            y_offset += 20
            for text in status_text:
                cv2.putText(
                    display_image,
                    text,
                    (20, y_offset),
                    font,
                    font_scale,
                    (0, 255, 255),
                    thickness,
                )
                y_offset += 20

        except Exception as e:
            cv2.putText(
                display_image,
                f"Robot Status: ERROR{e}",
                (20, y_offset),
                font,
                font_scale,
                (0, 0, 255),
                thickness,
            )

        return display_image

    def _create_depth_colormap(self, depth_data: np.ndarray) -> np.ndarray:
        """Create colorized depth visualization."""
        # Normalize depth data for visualization
        depth_normalized = np.zeros_like(depth_data, dtype=np.uint8)
        valid_depth = (depth_data > self.cfg.MIN_DEPTH[self.active_camera]) & (depth_data < self.cfg.MAX_DEPTH[self.active_camera])

        if np.any(valid_depth):
            depth_min = np.min(depth_data[valid_depth])
            depth_max = np.max(depth_data[valid_depth])
            depth_normalized[valid_depth] = (
                (depth_data[valid_depth] - depth_min) / (depth_max - depth_min) * 255
            ).astype(np.uint8)

        # Apply colormap
        depth_colormap = cv2.applyColorMap(depth_normalized, cv2.COLORMAP_JET)

        # Resize to match main window if needed
        if (
            self.current_color_image is not None
            and depth_colormap.shape[:2] != self.current_color_image.shape[:2]
        ):
            depth_colormap = cv2.resize(
                depth_colormap,
                (self.current_color_image.shape[1], self.current_color_image.shape[0]),
            )

        return depth_colormap

    def _record_frame(self):
        """Record current frame data from all cameras."""
        try:
            self.recordings["timestamps"].append(time.time())
            self.recordings["robot_poses"].append(
                self.robot.call("get_pose_matrix")["pose_matrix"]
            )
            self.recordings["gripper_widths"].append(
                self.robot.call("get_gripper_width")["gripper_width"]
            )
            self.recordings["gripper_state"].append(self.gripper_state)
            self.recordings["active_camera"].append(self.active_camera)

            # Record segmentation data #TODO:: legacy, replace or remove
            if self.enable_sam2 and self.sam2_segmentator:
                best_mask = self.sam2_segmentator.get_best_mask()
                self.recordings["segmentation_masks"].append(best_mask)
                self.recordings["segmentation_points"].append(
                    self.sam2_segmentator.segmentation_points.copy()
                )
            else:
                self.recordings["segmentation_masks"].append(None)
                self.recordings["segmentation_points"].append([])

            # Record Orbbec data
            if "orbbec" in self.camera_images:
                self.recordings["orbbec_color_images"].append(
                    self.camera_images["orbbec"]
                )
            else:
                self.recordings["orbbec_color_images"].append(None)

            if "orbbec" in self.camera_depth_data:
                self.recordings["orbbec_depth_data"].append(
                    self.camera_depth_data["orbbec"]
                )
            else:
                self.recordings["orbbec_depth_data"].append(None)

            # Record RealSense data
            for i, rs_name in enumerate(["rs_D435", "rs_D405"], 1):
                if i == 1:
                    i = "D435"
                elif i == 2:
                    i = "D405"
                key = f"rs{i}_color_images"
                if rs_name in self.camera_images:
                    self.recordings[key].append(self.camera_images[rs_name])
                else:
                    self.recordings[key].append(None)

                key = f"rs{i}_depth_data"
                if rs_name in self.camera_depth_data:
                    self.recordings[key].append(self.camera_depth_data[rs_name])

                key = f"rs{i}_depth_scale"
                if rs_name in self.camera_depth_data:
                    scale = self.camera_depth_data_scale[rs_name]
                    self.recordings[key].append(scale)

            # Record digit frames if available
            for i, (key, digit) in enumerate(self.digit_sensors.items()):
                try:
                    frame = digit.get_frame()
                    self.recordings[f"digit{i+1}_frames"].append(frame)
                except Exception as e:
                    print(f"Error getting frame from {key}: {e}")
                    self.recordings[f"digit{i+1}_frames"].append(None)

        except Exception as e:
            print(f"Error recording frame: {e}")

    def _display_digit_frames(self):
        """Display digit sensor frames in separate windows."""
        for i, (key, digit) in enumerate(self.digit_sensors.items()):
            try:
                frame = digit.get_frame()
                cv2.imshow(f"Digit {i+1}", frame)
            except Exception as e:
                print(f"Error displaying frame from {key}: {e}")
                pass

    def _initialize_opencv_windows(self):
        """Initialize OpenCV windows with mouse callback."""
        cv2.namedWindow(self.main_window, cv2.WINDOW_NORMAL)
        cv2.namedWindow(self.depth_window, cv2.WINDOW_NORMAL)
        
        # Initialize segmentation window if SAM2 is enabled
        if self.enable_sam2:
            cv2.namedWindow(self.segmentation_window, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.segmentation_window, 640, 480)
            
        # Initialize RealSense windows
        for window_name in self.realsense_windows.values():
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window_name, 640, 480)

        # Resize main windows
        cv2.resizeWindow(self.main_window, self.window_size[self.active_camera][0], self.window_size[self.active_camera][1])
        cv2.resizeWindow(self.depth_window, 640, 480)

        # Set mouse callback for main window
        cv2.setMouseCallback(self.main_window, self._mouse_callback)

        # Position windows
        cv2.moveWindow(self.main_window, 0, 0)
        cv2.moveWindow(self.depth_window, self.window_size[self.active_camera][0] + 10, 0)
        
        # Position segmentation window if enabled
        if self.enable_sam2:
            cv2.moveWindow(self.segmentation_window, self.window_size[self.active_camera][0] + 10, 500)

        # Position RealSense windows
        for i, window_name in enumerate(self.realsense_windows.values()):
            cv2.moveWindow(window_name, 650 * i, 500)

    def _mouse_callback(self, event, x, y, flags, param):
        """Handle mouse clicks for point-and-click movement and segmentation."""
        if self.segmentation_mode and self.enable_sam2 and len(self.sam2_segmentators) > 0:
            if event == cv2.EVENT_LBUTTONDOWN:
                print(f"Added foreground point at ({x}, {y})")
                if self.active_camera not in self.prompt_points.keys():
                    self.prompt_points[self.active_camera] = []
                self.prompt_points[self.active_camera].append((x, y))
                # If not already started, begin streaming segmentation
                if not hasattr(self, "sam2_streaming_started") or not self.sam2_streaming_started.get(self.active_camera, False):
                    self.sam2_segmentators[self.active_camera].start_streaming_prompt(
                        frame=self.current_color_image,  # This must be set in your main loop
                        points=self.prompt_points[self.active_camera],
                        labels=[1],
                        obj_id=1
                    )
                    self.sam2_streaming_started[self.active_camera] = True
                    print("Started SAM2 streaming segmentation.")
                return
            
        # Original mouse functionality for point-and-click movement
        if event != cv2.EVENT_LBUTTONDOWN:
            return

        # Only allow mouse control when depth data is available
        if self.depth_data is None:
            print("Mouse control not available, no depth data")
            return

        try:
            # Get window size to convert coordinates
            if self.current_color_image is None:
                return

            img_height, img_width = self.current_color_image.shape[:2]

            # Convert window coordinates to image coordinates
            pixel_x = int(x * img_width / self.window_size[self.active_camera][0])
            pixel_y = int(y * img_height / self.window_size[self.active_camera][1])

            if (
                pixel_y < 0
                or pixel_y >= self.depth_data.shape[0]
                or pixel_x < 0
                or pixel_x >= self.depth_data.shape[1]
            ):
                print("Click outside image bounds")
                return

            pixel_z = self.depth_data[pixel_y, pixel_x]
            if pixel_z <= self.cfg.MIN_DEPTH[self.active_camera] or pixel_z >= self.cfg.MAX_DEPTH[self.active_camera]:
                print("Invalid depth value")
                print(f"Depth at ({pixel_x}, {pixel_y}): {pixel_z} mm or 0.1mm for D405")
                return

            # Use the appropriate camera extrinsics
            camera_extrinsics = self.camera_extrinsics.get(
                self.active_camera, np.eye(4)
            )

            scale = 1 / self.camera_depth_data_scale.get(self.active_camera, 1/1000.0)

            translation = [
                (pixel_x - self.cfg.CAMERA_INTRINSICS[self.active_camera]["cx"])
                * pixel_z
                / self.cfg.CAMERA_INTRINSICS[self.active_camera]["fx"]
                / scale,
                (pixel_y - self.cfg.CAMERA_INTRINSICS[self.active_camera]["cy"])
                * pixel_z
                / self.cfg.CAMERA_INTRINSICS[self.active_camera]["fy"]
                / scale,
                pixel_z / scale]


            # Apply camera extrinsics
            translation = (
                np.dot(camera_extrinsics[:3, :3], translation)
                + camera_extrinsics[:3, 3]
            )

            # Get current orientation
            current_pose = np.array(self.robot.call("get_pose_matrix")["pose_matrix"])
            rotation = current_pose[:3, :3]
            current_rotation = R.from_matrix(rotation).as_euler("xyz", degrees=False)

            # if z-component smaller than 0.05 set it to 0.05
            if translation[2] < 0.05:
                translation[2] = 0.05

            print(f"Moving to: {translation.tolist()}")
            result = self.robot.call(
                "set_cartesian_position",
                {
                    "position": translation.tolist(),
                    "orientation": current_rotation.tolist(),
                },
            )
            print(result)

        except Exception as e:
            print(f"Error in mouse callback: {e}")

    def _run_force_model(self):
        # this runs in the background thread
        tactile_images = self.force_controller.run_model()
        # hand the result back
        self._force_queue.put(tactile_images)
        self._force_running = False

    def _handle_keyboard_input(self, key: int) -> bool:
        """Handle keyboard input for robot control. Returns True to continue, False to quit."""
        try:
            # Quit on 'e'
            if key == ord("e"):
                return False

            # Camera switching
            if key == ord("1"):
                if self.enable_orbbec:
                    self.active_camera = "orbbec"
                    print("Switched to Orbbec camera")
                    cv2.resizeWindow(self.main_window, self.cfg.CAMERA_RESOLUTIONS["orbbec"][0], self.cfg.CAMERA_RESOLUTIONS["orbbec"][1])
                return True
            elif key == ord("2"):
                if "rs_D435" in self.realsense_cameras:
                    self.active_camera = "rs_D435"
                    print("Switched to RealSense camera 1")
                    # resize main window to match RealSense camera resolution
                    cv2.resizeWindow(self.main_window,self.cfg.CAMERA_RESOLUTIONS["rs_D435"][0], self.cfg.CAMERA_RESOLUTIONS["rs_D435"][1])
                return True
            elif key == ord("3"):
                if "rs_D405" in self.realsense_cameras:
                    self.active_camera = "rs_D405"
                    print("Switched to RealSense camera 2")
                    cv2.resizeWindow(self.main_window, self.cfg.CAMERA_RESOLUTIONS["rs_D405"][0], self.cfg.CAMERA_RESOLUTIONS["rs_D405"][1])
                return True

            # -------- RoMa controls --------
            elif key == ord("4"):
                self._roma_set_image_from_active('A')
                return True
            elif key == ord("5"):
                self._roma_set_image_from_active('B')
                return True
            elif key == ord("6"):
                ok = self._roma_launch_clicks_and_run()
                if ok:
                    self._roma_show_window()
                return True
            elif key == ord("7"):
                self._roma_show_window()
                return True
            elif key == ord("8"):
                self._roma_push_matches_to_tracker()
                return True
            # --------------------------------

            # Home robot on ESC
            if key == 27:
                print("ESC pressed, homing robot...")
                print(self.robot.call("home_robot"))
                return True

            # SAM2 segmentation controls
            if self.enable_sam2:
                if key == ord("v"):  # Toggle segmentation mode
                    self.segmentation_mode = not self.segmentation_mode
                    print(f"Segmentation mode {'enabled' if self.segmentation_mode else 'disabled'}")
                    return True
                elif key == ord("x"):  # Toggle segmentation overlay
                    self.show_segmentation = not self.show_segmentation
                    print(f"Segmentation overlay {'shown' if self.show_segmentation else 'hidden'}")
                    if not self.show_segmentation:
                        cv2.destroyWindow(self.segmentation_window)
                    return True

            # Toggle tracking mode: 'c'
            if key == ord("c"):
                # If Shift+C (capital C) pressed, hard reset
                self.cotracker.ensure_loaded()
                self.cotracker.start(bound_camera=self.active_camera, seed_frame_rgb=self.current_color_image)
                if not self.cotracker.launch_click_ui_and_set_queries(self.current_color_image):
                    self.cotracker.reset()
                    self.tracking_mode = False
                else:
                    self.tracking_mode = True
                    self.cotracker.resume()
                return True
            
            if key == ord("y"):  # pick target reference indices from IMAGE (main camera)
                try:
                    if not (self.enable_pose_tracker and self.pose_reconstructor):
                        print("Pose reconstructor not available.")
                        return True

                    tracker = self.pose_reconstructor.tracker
                    target_geom = getattr(tracker, "target_pcd", None) or getattr(tracker, "target_pcd_raw", None)
                    if target_geom is None:
                        print("No target geometry found on tracker.")
                        return True
                    if not isinstance(target_geom, o3d.geometry.PointCloud):
                        print("target geometry must be a PointCloud for index mapping.")
                        return True

                    # --- Provide your main camera params here ---
                    # Example placeholders; replace with your real values/sources:
                    fx, fy, cx, cy = (
                        self.cfg.CAMERA_INTRINSICS[self.active_camera]["fx"],
                        self.cfg.CAMERA_INTRINSICS[self.active_camera]["fy"],
                        self.cfg.CAMERA_INTRINSICS[self.active_camera]["cx"],
                        self.cfg.CAMERA_INTRINSICS[self.active_camera]["cy"],
                    )
                    width, height   = self.window_size[self.active_camera]
                    
                    K = (fx, fy, cx, cy)

                    # Compose cam2world from cam2robot and robot2world if needed
                    T_cam_world = np.eye(4) @ self.camera_extrinsics.get(self.active_camera, np.eye(4)) # similar robot and world frame

                    print("Render: click to pick; press 'q' when done.")
                    color, depth = render_geometry_from_camera(
                        target_geom,
                        K=K, width=width, height=height,
                        T_cam_world=T_cam_world,
                    )
                    picked = pick_reference_indices_on_image_from_camera(
                        target_pcd=target_geom,
                        K=K, width=width, height=height,
                        T_cam_world=T_cam_world,
                        match_radius=0.01  # meters; tune for your data density
                    )

                    if picked.size == 0:
                        print("No indices picked.")
                        return True

                    self.target_ref_indices = picked
                    print(f"Picked reference indices: {self.target_ref_indices}")
                    self.pose_reconstructor.set_reference_indices(self.target_ref_indices)
                    print(f"Picked {picked.size} target indices.")

                    # set roma image from image
                    self.roma_set_image_from_image("A",color)
                except Exception as e:
                    print(f"Reference picking (image-based) failed: {e}")
                return True


            # Check if robot is moving
            if not self._is_robot_stationary():
                print("Robot is still moving, please wait...")
                return True

            # Pause/Resume tracking: 'p'
            if key == ord("p") and self.tracking_mode:
                if self.cotracker.is_active:
                    self.cotracker.pause()
                else:
                    self.cotracker.resume()
                print(f"Tracking {'resumed' if self.tracker_active else 'paused'}")
                return True

            # Get current pose
            current_pose = np.array(self.robot.call("get_pose_matrix")["pose_matrix"])
            current_translation = current_pose[:3, 3].copy()
            rotation = current_pose[:3, :3]
            current_rotation = R.from_matrix(rotation).as_euler("xyz", degrees=False)

            # Handle movement keys
            if key == ord("d"):  # Move +X
                current_translation[0] += self.cfg.CONTROL_INCREMENT
            elif key == ord("a"):  # Move -X
                current_translation[0] -= self.cfg.CONTROL_INCREMENT
            elif key == ord("w"):  # Move +Y
                current_translation[1] += self.cfg.CONTROL_INCREMENT
            elif key == ord("s"):  # Move -Y
                current_translation[1] -= self.cfg.CONTROL_INCREMENT
            elif key == ord("q"):  # Move +Z
                current_translation[2] += self.cfg.CONTROL_INCREMENT
            elif key == ord("z"):  # Move -Z
                current_translation[2] -= self.cfg.CONTROL_INCREMENT

            # Handle rotation keys
            elif key == ord("i"):  # Rotate +Z
                current_rotation[2] += self.cfg.ROTATION_INCREMENT
            elif key == ord("k"):  # Rotate -Z
                current_rotation[2] -= self.cfg.ROTATION_INCREMENT
            elif key == ord("l"):  # Rotate +Y
                current_rotation[1] += self.cfg.ROTATION_INCREMENT
            elif key == ord("j"):  # Rotate -Y
                current_rotation[1] -= self.cfg.ROTATION_INCREMENT
            elif key == ord("u"):  # Rotate +X
                current_rotation[0] += self.cfg.ROTATION_INCREMENT
            elif key == ord("o"):  # Rotate -X
                current_rotation[0] -= self.cfg.ROTATION_INCREMENT

            # Handle gripper controls
            elif key == ord("t"):  # Open gripper
                self._adjust_gripper(self.cfg.GRIPPER_INCREMENT)
                return True
            elif key == ord("r"):  # Close gripper
                self._adjust_gripper(-self.cfg.GRIPPER_INCREMENT)
                return True
            elif key == ord("b"):  # Gripper open command
                print(self.robot.call("gripper_open"))
                self.gripper_state = True
                return True
            elif key == ord("n"):  # Gripper close command
                print(self.robot.call("gripper_close"))
                self.gripper_state = False
                return True
            # adjust gripper with force control
            elif key == ord("f"):  # Increase gripper force
                # spawn thread, mark as running
                self._force_thread = threading.Thread(
                    target=self._run_force_model, daemon=True
                )
                self._force_running = True
                self._force_thread.start()
                print("*** Force model started in background ***")
            elif key == ord("m"):
                # go to mask centroid
                if self.mask_centroid is None:
                    print("No mask centroid available")
                    return True
                print(f"Moving to mask centroid: {self.mask_centroid}")
                # Get window size to convert coordinates
                if self.current_color_image is None:
                    return True

                img_height, img_width = self.current_color_image.shape[:2]

                # Convert window coordinates to image coordinates
                pixel_x = int(self.mask_centroid[0] * img_width / self.window_size[self.active_camera][0])
                pixel_y = int(self.mask_centroid[1] * img_height / self.window_size[self.active_camera][1])

                if (
                    pixel_y < 0
                    or pixel_y >= self.depth_data.shape[0]
                    or pixel_x < 0
                    or pixel_x >= self.depth_data.shape[1]
                ):
                    print("Click outside image bounds")
                    return True

                pixel_z = self.depth_data[pixel_y, pixel_x]
                if pixel_z <= self.cfg.MIN_DEPTH[self.active_camera] or pixel_z >= self.cfg.MAX_DEPTH[self.active_camera]:
                    print("Invalid depth value")
                    print(f"Depth at ({pixel_x}, {pixel_y}): {pixel_z} mm")
                    return True

                # Use the appropriate camera extrinsics
                camera_extrinsics = self.camera_extrinsics.get(
                    self.active_camera, np.eye(4)
                )

                # Calculate 3D position
                translation = [
                    (pixel_x - self.cfg.CAMERA_INTRINSICS[self.active_camera]["cx"])
                    * pixel_z
                    / self.cfg.CAMERA_INTRINSICS[self.active_camera]["fx"]
                    / 1000.0,
                    (pixel_y - self.cfg.CAMERA_INTRINSICS[self.active_camera]["cy"])
                    * pixel_z
                    / self.cfg.CAMERA_INTRINSICS[self.active_camera]["fy"]
                    / 1000.0,
                    pixel_z / 1000.0,
                ]#TODO: remove scale hardcode

                # Apply camera extrinsics
                current_translation = (
                    np.dot(camera_extrinsics[:3, :3], translation)
                    + camera_extrinsics[:3, 3]
                )

                # Get current orientation
                current_pose = np.array(self.robot.call("get_pose_matrix")["pose_matrix"])
                rotation = current_pose[:3, :3]
                current_rotation = R.from_matrix(rotation).as_euler("xyz", degrees=False)

                # if z-component smaller than 0.05 set it to 0.05
                if current_translation[2] < 0.05:
                    current_translation[2] = 0.05


            # Handle mode switches
            elif key == ord("g"):  # Enable guiding mode
                print(self.robot.call("set_guiding_mode", True))
                return True
            elif key == ord("h"):  # Disable guiding mode
                print(self.robot.call("set_guiding_mode", False))
                return True
            else:
                return True

            # Execute movement
            result = self.robot.call(
                "set_cartesian_position",
                {
                    "position": current_translation.tolist(),
                    "orientation": current_rotation.tolist(),
                },
            )
            print(result)

        except Exception as e:
            print(f"Error in keyboard input handler: {e}")

        return True

    def _adjust_gripper(self, delta: float):
        """Adjust gripper width by delta amount."""
        try:
            current_width = self.robot.call("get_gripper_width")["gripper_width"]
            print(f"Current gripper width: {current_width:.2f}")
            new_width = float(np.clip(current_width + delta, 0, 1))
            result = self.robot.call("set_gripper_width", new_width)
            print(f"Gripper width: {current_width:.2f} -> {new_width:.2f}")
            print(result)
        except Exception as e:
            print(f"Error adjusting gripper: {e}")

    def _is_robot_stationary(self) -> bool:
        """Check if robot is stationary."""
        try:
            velocities = self.robot.call("get_joint_velocity")["joint_velocity"]
            return np.all(np.abs(velocities) < 0.006)
        except Exception as e:
            print(f"Error checking robot velocity: {e}")
            return False

    def _print_instructions(self):
        """Print control instructions to console."""
        print("\n" + "=" * 60)
        for instruction in self.instructions:
            print(instruction)
        print("=" * 60 + "\n")

    def save_recordings(self, filename: Optional[str] = None):
        """Save recorded data to file."""
        if not self.enable_recording or not self.recordings:
            print("No recordings to save")
            return

        if filename is None:
            filename = f"recording_{int(time.time())}.npz"

        self.recordings["metadata"]["total_frames"] = len(self.recordings["timestamps"])
        self.recordings["metadata"]["recording_duration"] = (
            self.recordings["timestamps"][-1] - self.recordings["timestamps"][0]
            if self.recordings["timestamps"]
            else 0
        )
        self.recordings["metadata"]["cameras_used"] = list(self.camera_images.keys())
        self.recordings["metadata"]["realsense_serials"] = self.REALSENSE_SERIALS

        try:
            experiment_dir = "data/recordings/pick_and_place"
            os.makedirs(experiment_dir, exist_ok=True)
            filename = os.path.join(experiment_dir, filename)
            np.savez_compressed(filename, **self.recordings)
            print(f"Recordings saved to {filename}")
        except Exception as e:
            print(f"Error saving recordings: {e}")

    def _signal_handler(self, sig, frame):
        """Handle Ctrl+C signal."""
        print("\nCtrl+C detected! Shutting down...")
        self.running = False
        # self.cleanup()
        sys.exit(0)

    def cleanup(self):
        """Clean up resources."""
        print("Performing cleanup...")

        # Enable guiding mode for safety
        if self.robot:
            try:
                self.robot.call("set_guiding_mode", True)
            except Exception as e:
                print(f"Error enabling guiding mode: {e}")

        # Save recordings if enabled
        if self.enable_recording:
            self.save_recordings()

        # Clean up Orbbec pipeline
        self.orbbec_camera.stop_stream()

        # Clean up RealSense cameras
        for rs_camera in self.realsense_cameras.values():
            try:
                rs_camera.stop_stream()
            except Exception:
                pass

        # Close OpenCV windows
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass

        # Disconnect digit sensors
        for digit in self.digit_sensors.values():
            try:
                digit.disconnect()
            except Exception:
                pass

        print("Cleanup complete")
    
    def _roma_set_image_from_active(self, role: str) -> None:
        """
        role: 'A' or 'B' – capture the current active camera RGB frame into RoMa image A/B.
        """
        if self.current_color_image is None:
            print("[RoMa] No current color image to set.")
            return
        if self.roma is None:
            print("[RoMa] Not initialized.")
            return

        img_bgr = cv2.cvtColor(self.current_color_image, cv2.COLOR_RGB2BGR)

        # if mask available mask the image
        if self.enable_sam2 and self.sam2_segmentators.get(self.active_camera):
            mask = self.sam2_segmentators[self.active_camera].get_best_mask()
            if mask is not None:
                img_bgr = cv2.bitwise_and(img_bgr, img_bgr, mask=mask)
                # convert all black pixels to white
                img_bgr[mask == 0] = [255, 255, 255]

        if role.upper() == 'A':
            self.roma_imgA_src = self.active_camera
            if self.roma.imgB_bgr is None:
                # set both to allow immediate side-by-side preview if needed
                self.roma.set_images(img_bgr, img_bgr)
            else:
                self.roma.set_images(img_bgr, self.roma.imgB_bgr)
            print(f"[RoMa] Set image A from {self.roma_imgA_src}")
        elif role.upper() == 'B':
            self.roma_imgB_src = self.active_camera
            if self.roma.imgA_bgr is None:
                self.roma.set_images(img_bgr, img_bgr)
            else:
                self.roma.set_images(self.roma.imgA_bgr, img_bgr)
            print(f"[RoMa] Set image B from {self.roma_imgB_src}")
        else:
            print("[RoMa] role must be 'A' or 'B'.")

    def roma_set_image_from_image(self, role: str, img_rgb: np.ndarray) -> None:
        """
        role: 'A' or 'B' – set the given RGB image into RoMa image A/B.
        img_rgb: HxWx3 RGB image as numpy array.
        """
        if img_rgb is None:
            print("[RoMa] Given image is None.")
            return
        if self.roma is None:
            print("[RoMa] Not initialized.")
            return

        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

        if role.upper() == 'A':
            self.roma_imgA_src = "given"
            if self.roma.imgB_bgr is None:
                # set both to allow immediate side-by-side preview if needed
                self.roma.set_images(img_bgr, img_bgr)
            else:
                self.roma.set_images(img_bgr, self.roma.imgB_bgr)
            print(f"[RoMa] Set image A from given image")
        elif role.upper() == 'B':
            self.roma_imgB_src = "given"
            if self.roma.imgA_bgr is None:
                self.roma.set_images(img_bgr, img_bgr)
            else:
                self.roma.set_images(self.roma.imgA_bgr, img_bgr)
            print(f"[RoMa] Set image B from given image")
        else:
            print("[RoMa] role must be 'A' or 'B'.")

    def _roma_launch_clicks_and_run(self) -> bool:
        """
        Launch the click UI on image A, run matching, sample B points, and build viz.
        Returns True if successful.
        """
        if self.roma is None or self.roma.imgA_bgr is None or self.roma.imgB_bgr is None:
            print("[RoMa] Set both images A and B first (keys 4 then 5).")
            return False

        roma_choice_success, pts = self.roma.launch_click_ui_and_set_queries()
        if not roma_choice_success:
            print("[RoMa] Click collection canceled or no points.")
            return False
        # Execute RoMa and sample
        try:
            res = self.roma.run_full()
        except Exception as e:
            print(f"[RoMa] run failed: {e}")
            return False

        self.roma_viz = res.get('viz', None)
        self.roma_queries_px = self.roma.queries_px_A.tolist() if self.roma.queries_px_A is not None else None
        print(f"[RoMa] Matched {0 if res['b_points_px'] is None else len(res['b_points_px'])} points.")
        return True

    def _roma_show_window(self) -> None:
        """Show (or refresh) the RoMa side-by-side viz window."""
        if self.roma_viz is None:
            print("[RoMa] Nothing to show yet. Run matching (key 6).")
            return
        cv2.namedWindow(self.roma_window_title, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.imshow(self.roma_window_title, self.roma_viz)

    def _roma_push_matches_to_tracker(self) -> None:
        """
        If pose reconstructor is active, push the 2D-2D correspondences to your
        object_observation_keypoints store for the currently active camera.
        """
        if self.roma is None or self.roma.sampled_B_norm is None or self.roma.sampled_cert is None:
            print("[RoMa] No sampled matches to push.")
            return
        if not (self.enable_pose_tracker and self.pose_reconstructor):
            print("[RoMa] Pose reconstructor not enabled.")
            return

        # Convert sampled certainties to a simple visibility mask
        cert = self.roma.sampled_cert.detach().cpu().numpy()
        H, W = self.roma.H_out, self.roma.W_out
        b_px = norm_to_px(self.roma.sampled_B_norm, H, W).detach().cpu().numpy().astype(np.int32)        

        vis_mask = cert >= self.roma_certainty_thresh
        pts = []
        for i, keep in enumerate(vis_mask):
            if not keep:
                pts.append([None, None])
            else:
                x, y = int(b_px[i, 0]), int(b_px[i, 1])
                pts.append([x, y])

        # Store as object_observation_keypoints (your code expects a list of [x,y] or None)
        self.object_observation_keypoints = pts
        print(f"[RoMa] Pushed {sum(vis_mask)} / {len(pts)} visible matches to object_observation_keypoints.")


def main():
    """Main entry point with example usage."""
    # Create controller with all cameras enabled
    controller = RobotInteractiveController(
        cfg_path = "/home/epon04yc/ontouch/collection/config/interactive_controller_cfg.yaml",# TODO: remove hardcode
        robot_url="http://172.29.4.15:8079/RPC2",
        digit_serials=("D20866","D20955"),
        enable_realsense=False,  # Enable RealSense camerasg
        enable_orbbec=True,  # Enable Orbbec camera
        enable_online_reconstruction=False,  # Enable online reconstruction
        enable_sam2=True,  # Enable SAM2 segmentation
        enable_force_controller=False,  # Enable force estimation controller
        enable_pose_tracker=True,
        enable_recording=False,  # Set to True to enable recording
        sam2_checkpoint="/mnt/dataset_drive/ayad/data/phantom-touch/models/sam2/checkpoints/sam2.1_hiera_small.pt",  # Path to SAM2 checkpoint
        gt_mesh_path="/home/epon04yc/ontouch/data/Print_Leader_SO_ARM100_08k_UP_Prusa_SO_ARM100_08k_2.stl",
        window_size={"orbbec":(1920, 1080),"rs_D435":(640, 480),"rs_D405":(640, 480)},  # Set window size for each camera
    )
    sparsh_cfg = OmegaConf.load("sparsh/config/force_estimation.yaml")
    # Run the controller
    controller.run(sparsh_cfg)


if __name__ == "__main__":
    main()