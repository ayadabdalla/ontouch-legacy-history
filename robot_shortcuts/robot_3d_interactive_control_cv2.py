import os
import signal
import sys
import cv2
import numpy as np
from omegaconf import DictConfig, OmegaConf
from playground.rpc_client import RPCClient
from pyorbbecsdk import AlignFilter, Config, OBSensorType, OBStreamType, Pipeline
from sparsh.scripts.digit_force_estimation import demo
from utils.orbbec_utils import frame_to_bgr_image
from scipy.spatial.transform import Rotation as R
from digit_interface import DigitHandler, Digit
from calibration.kalibr_detector import RealSenseCamera
import time
from typing import Optional, Dict, List, Tuple
import threading
import hydra


class RobotInteractiveController:
    """
    Interactive robot controller with camera visualization and optional recording.
    Uses OpenCV for display - works well over SSH X forwarding.

    Features:
    - Real-time camera feed with depth sensing (Orbbec + dual RealSense)
    - Interactive robot control via keyboard and mouse
    - Optional data recording for later analysis
    - Dual digit sensor integration
    - Multi-camera support with synchronized display
    """

    # Constants
    MIN_DEPTH = 20  # mm
    MAX_DEPTH = 10000  # mm
    CONTROL_INCREMENT = 0.02  # Amount to move joints per keypress
    ROTATION_INCREMENT = 0.1  # Amount to rotate joints per keypress

    # Camera intrinsics (Orbbec)
    CAMERA_INTRINSICS = {"fx": 1124.38, "fy": 1123.93, "cx": 951.31, "cy": 543.694}

    # Camera extrinsics paths
    CAMERA_EXTRINSICS_PATHS = {
        "rsd435": "/home/epon04yc/ontouch/calibration/data/realsense_opposite/robotbase_camera_transform_realsense_opposite_fr4.npy",
        "orbbec": "/home/epon04yc/ontouch/calibration/data/orbbec/robotbase_camera_transform_orbbec_fr4.npy",
        "rsd405": "/home/epon04yc/ontouch/calibration/data/realsense/robotbase_camera_transform_realsense_fr4.npy",
    }

    # Orbbec camera extrinsics (existing)
    ORBBEC_EXTRINSICS = np.array(
        [
            [
                -0.03704623734200401,
                -0.9991748636603652,
                -0.016648367129863853,
                0.600499526933282,
            ],
            [
                -0.9992803240078048,
                0.03717572248106788,
                -0.007536558157928927,
                -0.19401345904144687,
            ],
            [
                0.008149254546099802,
                0.016357184577470783,
                -0.9998330021373778,
                1.2010664435328204,
            ],
            [0, 0, 0, 1],
        ]
    )

    # RealSense camera serial numbers
    REALSENSE_SERIALS = {"rs_1": "244222071045", "rs_2": "218622278131"}

    def __init__(
        self,
        robot_url: str = "http://172.29.4.15:8000/RPC2",
        digit_serials: Tuple[str, str] = ("D20866", "D20955"),
        enable_recording: bool = False,
        window_size: Tuple[int, int] = (1920, 1080),
        enable_realsense: bool = True,
        enable_orbbec: bool = True,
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
        """
        self.robot_url = robot_url
        self.digit_serials = digit_serials
        self.enable_recording = enable_recording
        self.window_size = window_size
        self.enable_realsense = enable_realsense
        self.enable_orbbec = enable_orbbec

        # Initialize components
        self.robot: Optional[RPCClient] = None
        self.pipeline: Optional[Pipeline] = None
        self.align_filter: Optional[AlignFilter] = None
        self.digit_sensors: Dict[str, Digit] = {}
        self.force_controller = None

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

        # Camera images storage
        self.camera_images: Dict[str, np.ndarray] = {}
        self.camera_depth_data: Dict[str, np.ndarray] = {}

        # OpenCV window names
        self.main_window = "Robot Interactive Controller"
        self.depth_window = "Depth View"
        self.realsense_windows = {
            "rs_1": "RealSense Camera 1",
            "rs_2": "RealSense Camera 2",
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
                "rs1_color_images": [],
                "rs2_color_images": [],
                "rs1_depth_data": [],
                "rs2_depth_data": [],
                "rs1_depth_scale": [],
                "rs2_depth_scale": [],
                "gripper_state": [],
                "active_camera": [],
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
            "Press 'e' to quit",
        ]

        # Setup signal handler
        signal.signal(signal.SIGINT, self._signal_handler)

    def initialize(self, cfg) -> bool:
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
                        rs_camera.initialize_stream(serial)
                        self.realsense_cameras[name] = rs_camera
                        print(
                            f"RealSense camera {name} ({serial}) initialized successfully"
                        )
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
                cfg,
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
        # Load Orbbec extrinsics
        self.camera_extrinsics["orbbec"] = self.ORBBEC_EXTRINSICS

        # Load RealSense extrinsics
        for camera_name, path in self.CAMERA_EXTRINSICS_PATHS.items():
            try:
                if os.path.exists(path):
                    extrinsics = np.load(path)
                    self.camera_extrinsics[camera_name] = extrinsics
                    print(f"Loaded extrinsics for {camera_name}")
                else:
                    print(
                        f"Warning: Extrinsics file not found for {camera_name}: {path}"
                    )
                    # Use identity matrix as fallback
                    self.camera_extrinsics[camera_name] = np.eye(4)
            except Exception as e:
                print(f"Error loading extrinsics for {camera_name}: {e}")
                self.camera_extrinsics[camera_name] = np.eye(4)

    def run(self, cfg):
        """
        Main execution loop.
        """
        if not self.initialize(cfg):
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
                            self.camera_depth_data[name + "_scale"] = scale

                            # Update main display if this RealSense is active camera
                            if self.active_camera == name:
                                self.current_color_image = image.copy()
                                # RealSense doesn't provide depth in this setup
                                self.depth_data = None
                            break
                    except Exception as e:
                        print(f"Error getting image from {name}: {e}")
                        continue

        # Create and display main view
        if self.current_color_image is not None:
            display_image = self._create_display_image(self.current_color_image)
            cv2.imshow(self.main_window, display_image)

        # Display depth visualization (only for Orbbec)
        if self.depth_data is not None and self.active_camera == "orbbec":
            depth_colormap = self._create_depth_colormap(self.depth_data)
            cv2.imshow(self.depth_window, depth_colormap)

        # Display individual camera feeds
        self._display_individual_camera_feeds()

        # Record data if enabled
        if self.enable_recording:
            self._record_frame()

        # Display digit frames
        self._display_digit_frames()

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
        cv2.rectangle(overlay, (10, 10), (450, 350), (0, 0, 0), -1)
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
        valid_depth = (depth_data > self.MIN_DEPTH) & (depth_data < self.MAX_DEPTH)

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
                (depth_data > self.MIN_DEPTH) & (depth_data < self.MAX_DEPTH),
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
            for i, rs_name in enumerate(["rs_1", "rs_2"], 1):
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
                    scale = self.camera_depth_data[rs_name + "_scale"]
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

    def _initialize_opencv_windows(self):
        """Initialize OpenCV windows with mouse callback."""
        cv2.namedWindow(self.main_window, cv2.WINDOW_NORMAL)
        cv2.namedWindow(self.depth_window, cv2.WINDOW_NORMAL)
        # Initialize RealSense windows
        for window_name in self.realsense_windows.values():
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window_name, 640, 480)

        # Resize main windows
        cv2.resizeWindow(self.main_window, self.window_size[0], self.window_size[1])
        cv2.resizeWindow(self.depth_window, 640, 480)

        # Set mouse callback for main window
        cv2.setMouseCallback(self.main_window, self._mouse_callback)

        # Position windows
        cv2.moveWindow(self.main_window, 0, 0)
        cv2.moveWindow(self.depth_window, self.window_size[0] + 10, 0)

        # Position RealSense windows
        for i, window_name in enumerate(self.realsense_windows.values()):
            cv2.moveWindow(window_name, 650 * i, 500)

    def _mouse_callback(self, event, x, y, flags, param):
        """Handle mouse clicks for point-and-click movement."""
        if event != cv2.EVENT_LBUTTONDOWN:
            return

        # Only allow mouse control with Orbbec camera (has depth data)
        if self.active_camera != "orbbec" or self.depth_data is None:
            print("Mouse control only available with Orbbec camera (has depth data)")
            return

        try:
            # Get window size to convert coordinates
            if self.current_color_image is None:
                return

            img_height, img_width = self.current_color_image.shape[:2]

            # Convert window coordinates to image coordinates
            pixel_x = int(x * img_width / self.window_size[0])
            pixel_y = int(y * img_height / self.window_size[1])

            if (
                pixel_y < 0
                or pixel_y >= self.depth_data.shape[0]
                or pixel_x < 0
                or pixel_x >= self.depth_data.shape[1]
            ):
                print("Click outside image bounds")
                return

            pixel_z = self.depth_data[pixel_y, pixel_x]

            if pixel_z <= 250 or pixel_z >= 5000:
                print("Invalid depth value")
                return

            # Use the appropriate camera extrinsics
            camera_extrinsics = self.camera_extrinsics.get(
                self.active_camera, np.eye(4)
            )

            # Calculate 3D position
            translation = [
                (pixel_x - self.CAMERA_INTRINSICS["cx"])
                * pixel_z
                / self.CAMERA_INTRINSICS["fx"]
                / 1000.0,
                (pixel_y - self.CAMERA_INTRINSICS["cy"])
                * pixel_z
                / self.CAMERA_INTRINSICS["fy"]
                / 1000.0,
                pixel_z / 1000.0,
            ]

            # Apply camera extrinsics
            translation = (
                np.dot(camera_extrinsics[:3, :3], translation)
                + camera_extrinsics[:3, 3]
            )

            # Get current orientation
            current_pose = np.array(self.robot.call("get_pose_matrix")["pose_matrix"])
            rotation = current_pose[:3, :3]
            current_rotation = R.from_matrix(rotation).as_euler("xyz", degrees=False)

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
                return True
            elif key == ord("2"):
                if "rs_1" in self.realsense_cameras:
                    self.active_camera = "rs_1"
                    print("Switched to RealSense camera 1")
                return True
            elif key == ord("3"):
                if "rs_2" in self.realsense_cameras:
                    self.active_camera = "rs_2"
                    print("Switched to RealSense camera 2")
                return True

            # Home robot on ESC
            if key == 27:
                print("ESC pressed, homing robot...")
                print(self.robot.call("home_robot"))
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
                self._adjust_gripper(0.2)
                return True
            elif key == ord("r"):  # Close gripper
                self._adjust_gripper(-0.2)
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
                    # self.recordings['digit1_frames'].append(tactile_images)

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
            return np.all(np.abs(velocities) < 0.002)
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
            experiment_dir = "recordings/pick_and_place"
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
        robot_url="http://172.29.4.15:8079/RPC2",
        digit_serials=("D20866", "D20955"),
        enable_recording=False,  # Set to True to enable recording
        window_size=(1920, 1080),
        enable_realsense=True,  # Enable RealSense cameras
        enable_orbbec=True,  # Enable Orbbec camera
    )
    cfg = OmegaConf.load("sparsh/config/force_estimation.yaml")
    # Run the controller
    controller.run(cfg)


if __name__ == "__main__":
    main()
