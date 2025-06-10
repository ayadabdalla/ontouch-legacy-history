import os
import signal
import sys
import cv2
import glfw
import numpy as np
from OpenGL.GL import *
from playground.rpc_client import RPCClient
from pyorbbecsdk import AlignFilter, Config, OBSensorType, OBStreamType, Pipeline
from utils.orbbec_utils import frame_to_bgr_image
from scipy.spatial.transform import Rotation as R
from digit_interface import DigitHandler, Digit
import time
from typing import Optional, Dict, List, Tuple
import subprocess



class RobotInteractiveController:
    """
    Interactive robot controller with camera visualization and optional recording.
    
    Features:
    - Real-time camera feed with depth sensing
    - Interactive robot control via keyboard and mouse
    - Optional data recording for later analysis
    - Dual digit sensor integration
    """
    
    # Constants
    MIN_DEPTH = 20  # mm
    MAX_DEPTH = 10000  # mm
    CONTROL_INCREMENT = 0.02  # Amount to move joints per keypress
    ROTATION_INCREMENT = 0.1  # Amount to rotate joints per keypress
    
    # Camera intrinsics
    CAMERA_INTRINSICS = {
        'fx': 1124.38,
        'fy': 1123.93,
        'cx': 951.31,
        'cy': 543.694
    }
    
    # Camera extrinsics
    CAMERA_EXTRINSICS = np.array([
        [-0.03704623734200401, -0.9991748636603652, -0.016648367129863853, 0.600499526933282],
        [-0.9992803240078048, 0.03717572248106788, -0.007536558157928927, -0.19401345904144687],
        [0.008149254546099802, 0.016357184577470783, -0.9998330021373778, 1.2010664435328204],
        [0, 0, 0, 1]
    ])
    
    def __init__(self, robot_url: str = "http://172.29.4.15:8000/RPC2", 
                 digit_serials: Tuple[str, str] = ("D20866", "D20955"),
                 enable_recording: bool = False,
                 window_size: Tuple[int, int] = (1920, 1080)):
        """
        Initialize the robot controller.
        
        Args:
            robot_url: URL for the robot RPC server
            digit_serials: Tuple of serial numbers for the two digit sensors
            enable_recording: Whether to record data during operation
            window_size: Size of the display window (width, height)
        """
        self.robot_url = robot_url
        self.digit_serials = digit_serials
        self.enable_recording = enable_recording
        self.window_size = window_size
        
        # Initialize components
        self.robot: Optional[RPCClient] = None
        self.pipeline: Optional[Pipeline] = None
        self.align_filter: Optional[AlignFilter] = None
        self.digit_sensors: Dict[str, Digit] = {}
        self.window = None
        self.texture_id = None
        
        # State variables
        self.depth_data: Optional[np.ndarray] = None
        self.gripper_state: bool = True
        self.running: bool = False
        
        # Recording data
        self.recordings = {
            'timestamps': [],
            'robot_poses': [],
            'gripper_widths': [],
            'digit1_frames': [],
            'digit2_frames': [],
            'color_images': [],
            'depth_data': [],
            'gripper_state': [],
            'metadata': {}
        } if enable_recording else None
        
        # Setup signal handler
        signal.signal(signal.SIGINT, self._signal_handler)
    
    def initialize(self) -> bool:
        """
        Initialize all components of the system.
        
        Returns:
            True if initialization successful, False otherwise
        """
        try:
            # Initialize robot connection
            print("Connecting to robot...")
            self.robot = RPCClient(self.robot_url)
            
            # Initialize camera pipeline
            print("Setting up camera pipeline...")
            for i in range(20):
                try:
                    self.pipeline = self._setup_pipeline()
                    self.align_filter = AlignFilter(align_to_stream=OBStreamType.COLOR_STREAM)
                except Exception as e:
                    print(f"Error setting up camera pipeline: {e}")
                    continue
                break
            if self.pipeline is None:
                print("Failed to initialize camera pipeline after multiple attempts")
                return False
            print("Camera pipeline initialized successfully")
            
            # Initialize digit sensors
            print("Initializing digit sensors...")
            for i, serial in enumerate(self.digit_serials):
                try:
                    digit = Digit(serial)
                    digit.connect()
                    self.digit_sensors[f'digit_{i+1}'] = digit
                    print(f"Digit sensor {i+1} ({serial}) connected successfully")
                except Exception as e:
                    print(f"Warning: Failed to initialize digit sensor {serial}: {e}")
            
            # Initialize display window
            print("Initializing display window...")
            # self._initialize_glfw_window_parallel_check()
            self.window = self._initialize_glfw_window()
            if self.window is None:
                return False
            
            self.texture_id = self._initialize_texture()
            
            print("Initialization complete!")
            return True
            
        except Exception as e:
            print(f"Initialization failed: {e}")
            return False
    
    def run(self):
        """
        Main execution loop.
        """
        if not self.initialize():
            print("Failed to initialize system")
            return
        
        self.running = True
        print("Starting main loop...")
        print("\nControls:")
        print("WASD/QZ - Move X/Y/Z axes")
        print("IJKL/UO - Rotate around axes")
        print("T/R - Open/Close gripper")
        print("B/N - Gripper open/close commands")
        print("G/H - Enable/Disable guiding mode")
        print("ESC - Home robot")
        print("Mouse click - Move to clicked point")
        
        try:
            while self.running and not glfw.window_should_close(self.window):
                self._process_frame()
                glfw.swap_buffers(self.window)
                glfw.poll_events()
                
        except KeyboardInterrupt:
            print("\nInterrupted by user")
        finally:
            self.cleanup()
    
    def _process_frame(self):
        """Process a single frame of data."""
        # Get camera frames
        color_image, depth_data = self._get_camera_frames()
        if color_image is None:
            return
        
        self.depth_data = depth_data
        
        # Update display
        self._upload_image_to_texture(self.texture_id, color_image)
        self._draw_texture_quad()
        
        # Record data if enabled
        if self.enable_recording:
            self._record_frame(color_image, depth_data)
        
        # Display digit frames
        self._display_digit_frames()
    
    def _get_camera_frames(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Get aligned color and depth frames from camera."""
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
            
            depth_data = np.frombuffer(
                depth_frame.get_data(), dtype=np.uint16
            ).reshape((depth_frame.get_height(), depth_frame.get_width()))
            
            depth_data = depth_data.astype(np.float32) * depth_frame.get_depth_scale()
            depth_data = np.where(
                (depth_data > self.MIN_DEPTH) & (depth_data < self.MAX_DEPTH), 
                depth_data, 0
            )
            
            return color_image, depth_data
            
        except Exception as e:
            print(f"Error getting camera frames: {e}")
            return None, None
    
    def _record_frame(self, color_image: np.ndarray, depth_data: np.ndarray):
        """Record current frame data."""
        try:
            self.recordings['timestamps'].append(time.time())
            self.recordings['robot_poses'].append(
                self.robot.call("get_pose_matrix")['pose_matrix']
            )
            self.recordings['gripper_widths'].append(
                self.robot.call("get_gripper_width")["gripper_width"]
            )
            self.recordings['color_images'].append(color_image)
            self.recordings['depth_data'].append(depth_data)
            self.recordings['gripper_state'].append(self.gripper_state)
            
            # Record digit frames if available
            for i, (key, digit) in enumerate(self.digit_sensors.items()):
                try:
                    frame = digit.get_frame()
                    self.recordings[f'digit{i+1}_frames'].append(frame)
                except Exception as e:
                    print(f"Error getting frame from {key}: {e}")
                    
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
        
        cv2.waitKey(1)
    
    def _mouse_callback(self, window, button, action, mods):
        """Handle mouse clicks for point-and-click movement."""
        if action != glfw.PRESS or self.depth_data is None:
            return
        
        try:
            # Get cursor position
            xpos, ypos = glfw.get_cursor_pos(window)
            width, height = glfw.get_framebuffer_size(window)
            
            # Convert to image coordinates
            pixel_x = int(xpos)
            pixel_y = int(height - ypos)
            
            if pixel_y < 0 or pixel_y >= self.depth_data.shape[0] or \
               pixel_x < 0 or pixel_x >= self.depth_data.shape[1]:
                print("Click outside image bounds")
                return
            
            pixel_z = self.depth_data[1080 - pixel_y, pixel_x]
            
            if pixel_z <= 250 or pixel_z >= 5000:
                print("Invalid depth value")
                return
            
            # Calculate 3D position
            pixel_y = 1080 - pixel_y
            translation = [
                (pixel_x - self.CAMERA_INTRINSICS['cx']) * pixel_z / self.CAMERA_INTRINSICS['fx'] / 1000.0,
                (pixel_y - self.CAMERA_INTRINSICS['cy']) * pixel_z / self.CAMERA_INTRINSICS['fy'] / 1000.0,
                pixel_z / 1000.0
            ]
            
            # Apply camera extrinsics
            translation = np.dot(self.CAMERA_EXTRINSICS[:3, :3], translation) + self.CAMERA_EXTRINSICS[:3, 3]
            
            # Get current orientation
            current_pose = np.array(self.robot.call("get_pose_matrix")['pose_matrix'])
            rotation = current_pose[:3, :3]
            current_rotation = R.from_matrix(rotation).as_euler('xyz', degrees=False)
            
            print(f"Moving to: {translation.tolist()}")
            result = self.robot.call("set_cartesian_position", {
                "position": translation.tolist(),
                "orientation": current_rotation.tolist()
            })
            print(result)
            
        except Exception as e:
            print(f"Error in mouse callback: {e}")
    
    def _key_callback(self, window, key, scancode, action, mods):
        """Handle keyboard input for robot control."""
        if action not in [glfw.PRESS, glfw.REPEAT]:
            return
        
        try:
            # Check if robot is moving
            if not self._is_robot_stationary():
                print("Robot is still moving, please wait...")
                return
            
            # Get current pose
            current_pose = np.array(self.robot.call("get_pose_matrix")['pose_matrix'])
            current_translation = current_pose[:3, 3].copy()
            rotation = current_pose[:3, :3]
            current_rotation = R.from_matrix(rotation).as_euler('xyz', degrees=False)
            
            # Handle movement keys
            if key == glfw.KEY_D:  # Move +X
                current_translation[0] += self.CONTROL_INCREMENT
            elif key == glfw.KEY_A:  # Move -X
                current_translation[0] -= self.CONTROL_INCREMENT
            elif key == glfw.KEY_W:  # Move +Y
                current_translation[1] += self.CONTROL_INCREMENT
            elif key == glfw.KEY_S:  # Move -Y
                current_translation[1] -= self.CONTROL_INCREMENT
            elif key == glfw.KEY_Q:  # Move +Z
                current_translation[2] += self.CONTROL_INCREMENT
            elif key == glfw.KEY_Z:  # Move -Z
                current_translation[2] -= self.CONTROL_INCREMENT
            
            # Handle rotation keys
            elif key == glfw.KEY_I:  # Rotate +Z
                current_rotation[2] += self.ROTATION_INCREMENT
            elif key == glfw.KEY_K:  # Rotate -Z
                current_rotation[2] -= self.ROTATION_INCREMENT
            elif key == glfw.KEY_L:  # Rotate +Y
                current_rotation[1] += self.ROTATION_INCREMENT
            elif key == glfw.KEY_J:  # Rotate -Y
                current_rotation[1] -= self.ROTATION_INCREMENT
            elif key == glfw.KEY_U:  # Rotate +X
                current_rotation[0] += self.ROTATION_INCREMENT
            elif key == glfw.KEY_O:  # Rotate -X
                current_rotation[0] -= self.ROTATION_INCREMENT
            
            # Handle gripper controls
            elif key == glfw.KEY_T:  # Open gripper
                self._adjust_gripper(0.2)
                return
            elif key == glfw.KEY_R:  # Close gripper
                self._adjust_gripper(-0.2)
                return
            elif key == glfw.KEY_B:  # Gripper open command
                print(self.robot.call("gripper_open"))
                self.gripper_state = True
                return
            elif key == glfw.KEY_N:  # Gripper close command
                print(self.robot.call("gripper_close"))
                self.gripper_state = False
                return
            
            # Handle mode switches
            elif key == glfw.KEY_G:  # Enable guiding mode
                print(self.robot.call("set_guiding_mode", True))
                return
            elif key == glfw.KEY_H:  # Disable guiding mode
                print(self.robot.call("set_guiding_mode", False))
                return
            elif key == glfw.KEY_ESCAPE:  # Home robot
                print(self.robot.call("home_robot"))
                return
            else:
                return
            
            # Execute movement
            result = self.robot.call("set_cartesian_position", {
                "position": current_translation.tolist(),
                "orientation": current_rotation.tolist()
            })
            print(result)
            
        except Exception as e:
            print(f"Error in key callback: {e}")
    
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
    
    def _setup_pipeline(self) -> Pipeline:
        """Setup camera pipeline."""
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
    
    def _initialize_glfw_window(self):
        """Initialize GLFW window with callbacks."""
        if not glfw.init():
            raise RuntimeError("GLFW initialization failed")
        
        window = glfw.create_window(
            self.window_size[0], self.window_size[1], 
            "Robot Interactive Controller", None, None
        )
        
        if not window:
            glfw.terminate()
            raise RuntimeError("GLFW window creation failed")
        
        glfw.make_context_current(window)
        glfw.set_key_callback(window, self._key_callback)
        glfw.set_mouse_button_callback(window, self._mouse_callback)
        
        return window
    

    def _initialize_glfw_window_parallel_check(self):
        """Initialize GLFW window with retries in a subprocess."""
        max_retries = 10
        for attempt in range(max_retries):
            result = subprocess.run([sys.executable, "./gl_launcher.py"])
            if result.returncode == 0:
                break
            elif result.returncode < 0:
                print(f"Segmentation fault during GLFW init (attempt {attempt+1})")
            else:
                print(f"GLFW init failed with exit code {result.returncode} (attempt {attempt+1})")
        return

    
    def _initialize_texture(self) -> int:
        """Initialize OpenGL texture."""
        texture_id = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, texture_id)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        return texture_id
    
    def _upload_image_to_texture(self, texture_id: int, image: np.ndarray):
        """Upload image to OpenGL texture."""
        flipped_image = cv2.flip(image, 0)
        height, width, _ = flipped_image.shape
        glBindTexture(GL_TEXTURE_2D, texture_id)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, width, height, 0, GL_BGR, GL_UNSIGNED_BYTE, flipped_image)
    
    def _draw_texture_quad(self):
        """Draw textured quad to display image."""
        glClear(GL_COLOR_BUFFER_BIT)
        glEnable(GL_TEXTURE_2D)
        glBegin(GL_QUADS)
        glTexCoord2f(0.0, 0.0)
        glVertex2f(-1.0, -1.0)
        glTexCoord2f(1.0, 0.0)
        glVertex2f(1.0, -1.0)
        glTexCoord2f(1.0, 1.0)
        glVertex2f(1.0, 1.0)
        glTexCoord2f(0.0, 1.0)
        glVertex2f(-1.0, 1.0)
        glEnd()
    
    def save_recordings(self, filename: Optional[str] = None):
        """Save recorded data to file."""
        if not self.enable_recording or not self.recordings:
            print("No recordings to save")
            return
        
        if filename is None:
            filename = f"recording_{int(time.time())}.npz"
        
        self.recordings['metadata']['total_frames'] = len(self.recordings['timestamps'])
        self.recordings['metadata']['recording_duration'] = (
            self.recordings['timestamps'][-1] - self.recordings['timestamps'][0]
            if self.recordings['timestamps'] else 0
        )
        
        try:
            experiment_dir = "recordings/utn_cup_pick_and_place"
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
        
        # Clean up resources
        if self.pipeline:
            try:
                self.pipeline.stop()
            except Exception:
                pass
        
        if self.window:
            try:
                glfw.terminate()
            except Exception:
                pass
        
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
    # Create controller with recording enabled
    controller = RobotInteractiveController(
        robot_url="http://172.29.4.15:8000/RPC2",
        digit_serials=("D20866", "D20955"),
        enable_recording=False,  # Set to False to disable recording
        window_size=(1920, 1080)
    )
    
    # Run the controller
    controller.run()


if __name__ == "__main__":
    main()