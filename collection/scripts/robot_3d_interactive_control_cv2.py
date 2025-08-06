import os
import signal
import sys
import cv2
import numpy as np
from omegaconf import OmegaConf
from playground.rpc_client import RPCClient
from pyorbbecsdk import AlignFilter, Config, OBSensorType, OBStreamType, Pipeline
from utils.orbbec_utils import frame_to_bgr_image
from scipy.spatial.transform import Rotation as R
from digit_interface import Digit
from calibration.kalibr_detector import RealSenseCamera
import time
from typing import List, Optional, Dict, Tuple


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

    # Constants
    # Depth range constants (adjusted based on camera type), data from official documentation
    MIN_DEPTH = {
        "orbbec": 500,  # mm
        "rs_D435": 280,  # mm
        "rs_D405": 700,  # 10^-4m
    }
    MAX_DEPTH = {
        "orbbec": 3860,  # mm
        "rs_D435": 10000,  # mm
        "rs_D405": 10000,  # 10^-4m, double the depth range specified for the best performance
    }

    CONTROL_INCREMENT = 0.02  # Amount to move joints per keypress
    ROTATION_INCREMENT = 0.1  # Amount to rotate joints per keypress
    GRIPPER_INCREMENT = 0.1  # Amount to open/close gripper per keypress

    # Camera intrinsics
    CAMERA_INTRINSICS = {
        "orbbec": {"fx": 1124.38, "fy": 1123.93, "cx": 951.31, "cy": 543.694},       
        "rs_D435": {"fx": 606.773, "fy": 607.003, "cx": 324.751, "cy": 244.706}, 
        "rs_D405": {"fx": 390.515, "fy": 390.041, "cx": 322.295, "cy": 241.648},
    }

    CAMERA_RESOLUTIONS = {
        "orbbec": (1920, 1080),  # Orbbec camera resolution
        "rs_D435": (640, 480),  # RealSense D435 resolution
        "rs_D405": (640, 480),  # RealSense D405 resolution
    }

    # Camera extrinsics paths
    CAMERA_EXTRINSICS_PATHS = {
        "rs_D435": "/home/epon04yc/ontouch/calibration/data/realsense_opposite/robotbase_camera_transform_realsense_opposite_fr4.npy",
        "orbbec": "/home/epon04yc/ontouch/calibration/data/orbbec/robotbase_camera_transform_orbbec_fr4.npy",
        "rs_D405": "/home/epon04yc/ontouch/calibration/data/realsense_D405_Side/robotbase_camera_transform_realsense_D405_Side_fr4.npy",
    }
    
    # RealSense camera serial numbers
    REALSENSE_SERIALS = {"rs_D435": "244222071045", "rs_D405": "218622278131"}

    def __init__(
        self,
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
        self.robot_url = robot_url
        self.digit_serials = digit_serials
        self.enable_recording = enable_recording
        self.window_size = window_size
        self.enable_realsense = enable_realsense
        self.enable_orbbec = enable_orbbec
        self.enable_sam2 = enable_sam2
        self.enable_force_controller = enable_force_controller
        self.sam2_model_cfg = sam2_model_cfg
        self.sam2_checkpoint = sam2_checkpoint
        self.realsene_D435_cfg = OmegaConf.load("/home/epon04yc/ontouch/calibration/conf/kalibr.yaml")
        # Initialize components
        self.robot: Optional[RPCClient] = None
        self.pipeline: Optional[Pipeline] = None
        self.align_filter: Optional[AlignFilter] = None
        self.digit_sensors: Dict[str, Digit] = {}
        self.force_controller = None
        self.mask_centroid: Optional[Tuple[int, int]] = None  # Centroid of the segmentation mask

        # RealSense cameras
        self.realsense_cameras: Dict[str, RealSenseCamera] = {}

        # Camera extrinsics matrices
        self.camera_extrinsics: Dict[str, np.ndarray] = {}

        # State variables
        self.depth_data: Optional[np.ndarray] = None
        self.gripper_state: bool = True
        self.running: bool = False
        self.current_color_image: Optional[np.ndarray] = None
        self.active_camera: str = "orbbec"  # Default active camera for mouse control
        
        # Segmentation state
        self.segmentation_mode: bool = False
        self.show_segmentation: bool = False
        self.prompt_points: List[Tuple[int, int]] = []  # Points for SAM2 segmentation

        # Camera images storage
        self.camera_images: Dict[str, np.ndarray] = {}
        self.camera_depth_data: Dict[str, np.ndarray] = {}
        self.camera_depth_data_scale: Dict[str, float] = {}

        # OpenCV window names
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
            "WASD/QZ - Move X/Y/Z axes",
            "IJKL/UO - Rotate around axes",
            "T/R - Open/Close gripper",
            "B/N - Gripper open/close commands",
            "G/H - Enable/Disable guiding mode",
            "1/2/3 - Switch active camera (Orbbec/RS1/RS2)",
            "ESC - Home robot",
            "Mouse click - Move to clicked point",
            "V - Toggle segmentation mode",
            "C - Clear segmentation points",
            "X - Toggle segmentation overlay",
            "Right click - Add background point (segmentation)",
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

            # Load camera extrinsics
            self._load_camera_extrinsics()

            # Initialize Orbbec camera pipeline
            if self.enable_orbbec:
                print("Setting up Orbbec camera pipeline...")
                for i in range(20):
                    try:
                        self.pipeline = self._setup_orbbec_pipeline()
                        self.align_filter = AlignFilter(
                            align_to_stream=OBStreamType.COLOR_STREAM
                        )
                        break
                    except Exception as e:
                        print(f"Error setting up Orbbec camera pipeline: {e}")
                        continue

                if self.pipeline is None:
                    print(
                        "Failed to initialize Orbbec camera pipeline after multiple attempts"
                    )
                    if not self.enable_realsense:
                        return False
                else:
                    print("Orbbec camera pipeline initialized successfully")

            # Initialize RealSense cameras
            if self.enable_realsense:
                print("Initializing RealSense cameras...")
                for name, serial in self.REALSENSE_SERIALS.items():
                    try:
                        rs_camera = RealSenseCamera()
                        rs_camera.initialize_stream(serial,self.realsene_D435_cfg)
                        self.realsense_cameras[name] = rs_camera
                        print(
                            f"RealSense camera {name} ({serial}) initialized successfully"
                        )
                        # get camera intrinsics
                        intrinsics = rs_camera.get_intrinsics()
                        print(f"Intrinsics for {name}: {intrinsics}")
                        self.CAMERA_INTRINSICS[name] = {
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

            # Initialize OpenCV windows
            print("Initializing display windows...")
            self._initialize_opencv_windows()

            if self.enable_sam2:
                # SAM2 segmentation
                from sam.src.sam2_class import SAM2Segmentator
                self.sam2_segmentator = SAM2Segmentator(
                    model_cfg=self.sam2_model_cfg,
                    checkpoint_path=self.sam2_checkpoint,
                )
            # Print SAM2 status
            # if self.enable_sam2 and self.sam2_segmentator and self.sam2_segmentator.predictor:
            if self.enable_sam2 and self.sam2_segmentator:
                print("SAM2 segmentation initialized successfully")
            elif self.enable_sam2:
                print("Warning: SAM2 segmentation requested but not available")
            from sparsh.scripts.digit_force_estimation import demo
            if self.enable_force_controller:
                force_controller_parameters = {
                    "kp_slow": 0.0025,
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
            
            print("Initialization complete!")
            return True

        except Exception as e:
            print(f"Initialization failed: {e}")
            return False

    def _load_camera_extrinsics(self):
        """Load camera extrinsics matrices from files."""
        # Load RealSense extrinsics
        for camera_name, path in self.CAMERA_EXTRINSICS_PATHS.items():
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
        if self.enable_orbbec and self.pipeline:
            color_image, depth_data = self._get_orbbec_frames()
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
                                # breakpoint()
                            break
                    except Exception as e:
                        print(f"Error getting image from {name}: {e}")
                        continue

        # # Update SAM2 with current image
        # if self.enable_sam2 and self.sam2_segmentator and self.current_color_image is not None:
        #     self.sam2_segmentator.set_image(self.current_color_image)

        # Create and display main view
        if self.current_color_image is not None:
            display_image = self._create_display_image(self.current_color_image)
            cv2.imshow(self.main_window, display_image)

        # Display depth visualization (only for Orbbec)
        if self.depth_data is not None and self.active_camera == "orbbec":
            depth_colormap = self._create_depth_colormap(self.depth_data)
            cv2.imshow(self.depth_window, depth_colormap)

        # Display segmentation view
        if self.enable_sam2 and self.show_segmentation and self.sam2_segmentator:
            self._display_segmentation_view()

        # Display individual camera feeds
        self._display_individual_camera_feeds()

        # Record data if enabled
        if self.enable_recording:
            self._record_frame()

        # Display digit frames
        self._display_digit_frames()

    def _display_segmentation_view(self):
        """Display streaming segmentation overlay in separate window."""
        if not self.sam2_segmentator or self.current_color_image is None:
            return

        # Only display overlay if streaming is active
        if hasattr(self, "sam2_streaming_started") and self.sam2_streaming_started:
            overlay,mask_centroid = self.sam2_segmentator.update_stream_frame(self.current_color_image, obj_id=1)
            self.mask_centroid = mask_centroid
        else:
            overlay = self.current_color_image.copy()

        if overlay is not None:
            cv2.imshow(self.segmentation_window, overlay)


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
                f"SAM2: {'Available' if (self.enable_sam2 and self.sam2_segmentator and self.sam2_segmentator.predictor) else 'Unavailable'}",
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
                f"Robot Status: ERROR",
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
        valid_depth = (depth_data > self.MIN_DEPTH[self.active_camera]) & (depth_data < self.MAX_DEPTH[self.active_camera])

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

    def _get_orbbec_frames(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Get aligned color and depth frames from Orbbec camera."""
        try:
            frames = self.pipeline.wait_for_frames(1000)
            if not frames:
                return None, None

            frames = self.align_filter.process(frames).as_frame_set()
            color_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame()

            if not color_frame or not depth_frame:
                return None, None

            color_image = frame_to_bgr_image(color_frame)
            if color_image is None:
                return None, None

            depth_data = np.frombuffer(depth_frame.get_data(), dtype=np.uint16).reshape(
                (depth_frame.get_height(), depth_frame.get_width())
            )

            depth_data = depth_data.astype(np.float32)
            depth_data = np.where(
                (depth_data > self.MIN_DEPTH["orbbec"]) & (depth_data < self.MAX_DEPTH["orbbec"]),
                depth_data,
                0,
            )

            return color_image, depth_data

        except Exception as e:
            print(f"Error getting Orbbec frames: {e}")
            return None, None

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
                # print(f"Error displaying frame from {key}: {e}")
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
        if self.segmentation_mode and self.enable_sam2 and self.sam2_segmentator:
            if event == cv2.EVENT_LBUTTONDOWN:
                print(f"Added foreground point at ({x}, {y})")
                self.prompt_points.append((x, y))
                # If not already started, begin streaming segmentation
                if not hasattr(self, "sam2_streaming_started") or not self.sam2_streaming_started:
                    self.sam2_segmentator.start_streaming_prompt(
                        frame=self.current_color_image,  # This must be set in your main loop
                        points=self.prompt_points,
                        labels=[1],
                        obj_id=1
                    )
                    self.sam2_streaming_started = True
                    print("Started SAM2 streaming segmentation.")
                return
            #     else:
            #         # Inject new point prompt mid-stream (optional feature)
            #         self.sam2_segmentator.video_predictor.add_new_prompt(
            #             frame_idx=self.sam2_segmentator.current_frame_idx - 1,
            #             obj_id=1,
            #             points=self.prompt_points,
            #             labels=[1]
            #         )
            #         print("Added new foreground prompt during streaming.")

            # elif event == cv2.EVENT_RBUTTONDOWN:
            #     print(f"Added background point at ({x}, {y})")
            #     if hasattr(self, "sam2_streaming_started") and self.sam2_streaming_started:
            #         self.sam2_segmentator.video_predictor.add_new_prompt(
            #             frame_idx=self.sam2_segmentator.current_frame_idx - 1,
            #             obj_id=1,
            #             points=[(x, y)],
            #             labels=[0]
            #         )
            #         print("Added background prompt during streaming.")

            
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
            if pixel_z <= self.MIN_DEPTH[self.active_camera] or pixel_z >= self.MAX_DEPTH[self.active_camera]:
                print("Invalid depth value")
                print(f"Depth at ({pixel_x}, {pixel_y}): {pixel_z} mm or 0.1mm for D405")
                return

            # Use the appropriate camera extrinsics
            camera_extrinsics = self.camera_extrinsics.get(
                self.active_camera, np.eye(4)
            )

            scale = 1 / self.camera_depth_data_scale.get(self.active_camera, 1/1000.0)

            translation = [
                (pixel_x - self.CAMERA_INTRINSICS[self.active_camera]["cx"])
                * pixel_z
                / self.CAMERA_INTRINSICS[self.active_camera]["fx"]
                / scale,
                (pixel_y - self.CAMERA_INTRINSICS[self.active_camera]["cy"])
                * pixel_z
                / self.CAMERA_INTRINSICS[self.active_camera]["fy"]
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
                    cv2.resizeWindow(self.main_window, self.CAMERA_RESOLUTIONS["orbbec"][0], self.CAMERA_RESOLUTIONS["orbbec"][1])
                return True
            elif key == ord("2"):
                if "rs_D435" in self.realsense_cameras:
                    self.active_camera = "rs_D435"
                    print("Switched to RealSense camera 1")
                    # resize main window to match RealSense camera resolution
                    cv2.resizeWindow(self.main_window,self.CAMERA_RESOLUTIONS["rs_D435"][0], self.CAMERA_RESOLUTIONS["rs_D435"][1])
                return True
            elif key == ord("3"):
                if "rs_D405" in self.realsense_cameras:
                    self.active_camera = "rs_D405"
                    print("Switched to RealSense camera 2")
                    cv2.resizeWindow(self.main_window, self.CAMERA_RESOLUTIONS["rs_D405"][0], self.CAMERA_RESOLUTIONS["rs_D405"][1])
                return True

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
                elif key == ord("c"):  # Clear segmentation points
                    if self.sam2_segmentator:
                        self.sam2_segmentator.clear_points() #TODO:: legacy, replace or remove
                        print("Cleared all segmentation points")
                    return True
                elif key == ord("x"):  # Toggle segmentation overlay
                    self.show_segmentation = not self.show_segmentation
                    print(f"Segmentation overlay {'shown' if self.show_segmentation else 'hidden'}")
                    if not self.show_segmentation:
                        cv2.destroyWindow(self.segmentation_window)
                    return True

            # Check if robot is moving
            if not self._is_robot_stationary():
                print("Robot is still moving, please wait...")
                return True

            # Get current pose
            current_pose = np.array(self.robot.call("get_pose_matrix")["pose_matrix"])
            current_translation = current_pose[:3, 3].copy()
            rotation = current_pose[:3, :3]
            current_rotation = R.from_matrix(rotation).as_euler("xyz", degrees=False)

            # Handle movement keys
            if key == ord("d"):  # Move +X
                current_translation[0] += self.CONTROL_INCREMENT
            elif key == ord("a"):  # Move -X
                current_translation[0] -= self.CONTROL_INCREMENT
            elif key == ord("w"):  # Move +Y
                current_translation[1] += self.CONTROL_INCREMENT
            elif key == ord("s"):  # Move -Y
                current_translation[1] -= self.CONTROL_INCREMENT
            elif key == ord("q"):  # Move +Z
                current_translation[2] += self.CONTROL_INCREMENT
            elif key == ord("z"):  # Move -Z
                current_translation[2] -= self.CONTROL_INCREMENT

            # Handle rotation keys
            elif key == ord("i"):  # Rotate +Z
                current_rotation[2] += self.ROTATION_INCREMENT
            elif key == ord("k"):  # Rotate -Z
                current_rotation[2] -= self.ROTATION_INCREMENT
            elif key == ord("l"):  # Rotate +Y
                current_rotation[1] += self.ROTATION_INCREMENT
            elif key == ord("j"):  # Rotate -Y
                current_rotation[1] -= self.ROTATION_INCREMENT
            elif key == ord("u"):  # Rotate +X
                current_rotation[0] += self.ROTATION_INCREMENT
            elif key == ord("o"):  # Rotate -X
                current_rotation[0] -= self.ROTATION_INCREMENT

            # Handle gripper controls
            elif key == ord("t"):  # Open gripper
                self._adjust_gripper(self.GRIPPER_INCREMENT)
                return True
            elif key == ord("r"):  # Close gripper
                self._adjust_gripper(-self.GRIPPER_INCREMENT)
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
                tactile_images = self.force_controller.run_model()
                if tactile_images is not None:
                    # convert to numpy array
                    tactile_images_np = np.array(tactile_images)
                    print(tactile_images_np.shape)
                    # append to recordings np array but not in one slot rather concatenate
                    # self.recordings['digit1_frames'].append(tactile_images) #TODO record from control loop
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
                if pixel_z <= self.MIN_DEPTH[self.active_camera] or pixel_z >= self.MAX_DEPTH[self.active_camera]:
                    print("Invalid depth value")
                    print(f"Depth at ({pixel_x}, {pixel_y}): {pixel_z} mm")
                    return True

                # Use the appropriate camera extrinsics
                camera_extrinsics = self.camera_extrinsics.get(
                    self.active_camera, np.eye(4)
                )

                # Calculate 3D position
                translation = [
                    (pixel_x - self.CAMERA_INTRINSICS[self.active_camera]["cx"])
                    * pixel_z
                    / self.CAMERA_INTRINSICS[self.active_camera]["fx"]
                    / 1000.0,
                    (pixel_y - self.CAMERA_INTRINSICS[self.active_camera]["cy"])
                    * pixel_z
                    / self.CAMERA_INTRINSICS[self.active_camera]["fy"]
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

    def _setup_orbbec_pipeline(self) -> Pipeline:
        """Setup Orbbec camera pipeline."""
        pipeline = Pipeline()
        config = Config()

        color_profile = pipeline.get_stream_profile_list(
            OBSensorType.COLOR_SENSOR
        ).get_default_video_stream_profile()
        depth_profile = pipeline.get_stream_profile_list(
            OBSensorType.DEPTH_SENSOR
        ).get_default_video_stream_profile()

        config.enable_stream(color_profile)
        config.enable_stream(depth_profile)
        pipeline.enable_frame_sync()
        pipeline.start(config)

        return pipeline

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
        self.cleanup()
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
        if self.pipeline:
            try:
                self.pipeline.stop()
            except Exception:
                pass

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


def main():
    """Main entry point with example usage."""
    # Create controller with all cameras enabled
    controller = RobotInteractiveController(
        robot_url="http://172.29.4.15:8080/RPC2",
        digit_serials=("D20866","D20955"),
        enable_recording=False,  # Set to True to enable recording
        window_size={"orbbec":(1920, 1080),"rs_D435":(640, 480),"rs_D405":(640, 480)},  # Set window size for each camera
        enable_realsense=True,  # Enable RealSense cameras
        enable_orbbec=True,  # Enable Orbbec camera
        enable_sam2=False,  # Enable SAM2 segmentation
        sam2_checkpoint="/mnt/dataset_drive/ayad/phantom-touch/models/sam2/checkpoints/sam2.1_hiera_small.pt",  # Path to SAM2 checkpoint
        enable_force_controller=False,  # Enable force estimation controller
    )
    sparsh_cfg = OmegaConf.load("sparsh/config/force_estimation.yaml")
    # Run the controller
    controller.run(sparsh_cfg)


if __name__ == "__main__":
    main()