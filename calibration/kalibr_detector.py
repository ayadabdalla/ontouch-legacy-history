#!/usr/bin/env python
import sys
import time
from typing import Optional, Tuple
import cv2
import numpy as np
import yaml
import os
from omegaconf import OmegaConf
from pyorbbecsdk import Config
from pyorbbecsdk import OBError
from pyorbbecsdk import OBSensorType, OBFormat
from pyorbbecsdk import Pipeline, FrameSet
from pyorbbecsdk import VideoStreamProfile
from playground.rpc_client import RPCClient
try:
    import pyrealsense2 as rs
except ImportError:
    print("Error: pyrealsense2 not installed. Please install with: pip install pyrealsense2")
    sys.exit(1)
import logging

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)
logger.addHandler(logging.StreamHandler())


class CameraInterface:
    """Base class for camera interfaces"""
    
    def __init__(self):
        self.pipeline = None
    
    def initialize_stream(self):
        """Initialize the camera stream"""
        raise NotImplementedError("Subclasses must implement initialize_stream")
    
    def get_image_from_stream(self, frame_index=0):
        """Get an image from the camera stream"""
        raise NotImplementedError("Subclasses must implement get_image_from_stream")
    
    def stop_stream(self):
        """Stop the camera stream"""
        if self.pipeline:
            self.pipeline.stop()


class OrbbecCamera(CameraInterface):
    """Orbbec camera implementation"""
    
    def initialize_stream(self):
        """Initialize the Orbbec camera stream and return the pipeline object."""
        config = Config()
        self.pipeline = Pipeline()
        try:
            profile_list = self.pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR)
            try:
                color_profile: VideoStreamProfile = profile_list.get_video_stream_profile(
                    1920, 0, OBFormat.RGB, 15
                )
            except OBError as e:
                print(e)
                color_profile = profile_list.get_default_video_stream_profile()
                print("color profile: ", color_profile)
            config.enable_stream(color_profile)
        except Exception as e:
            print(e)
            return None
        self.pipeline.start(config)
        print("Orbbec stream started")
        return self.pipeline

    def get_image_from_stream(self, frame_index=0):
        """Get an image from the Orbbec camera stream"""
        if not self.pipeline:
            return None
            
        if frame_index == 0:
            frames: FrameSet = self.pipeline.wait_for_frames(5000)
            # skip first 10 frames for stability
            for _ in range(20):
                frames = self.pipeline.wait_for_frames(100)
        else:
            frames: FrameSet = self.pipeline.wait_for_frames(1000)
        
        if frames is None:
            return None
        color_frame = frames.get_color_frame()
        if color_frame is None:
            return None
        color_image = color_frame.get_data()
        color_image = color_image.reshape((1080, 1920, 3))
        color_image = cv2.cvtColor(color_image, cv2.COLOR_RGB2BGR)
        return color_image


class RealSenseCamera(CameraInterface):
    """RealSense camera implementation"""
    
    def initialize_stream(self, serial_number=None):
        """Initialize the RealSense camera stream and return the pipeline object.
        
        Args:
            serial_number (str, optional): Serial number of the RealSense device to use. If None, uses the first available.
        
        Returns:
            rs.pipeline: The initialized pipeline.
        """
        ctx = rs.context()
        connected_devices = ctx.query_devices()
        
        if not connected_devices:
            raise RuntimeError("No RealSense devices found.")
        
        selected_device = None
        if serial_number:
            for dev in connected_devices:
                if dev.get_info(rs.camera_info.serial_number) == serial_number:
                    selected_device = dev
                    break
            if selected_device is None:
                raise ValueError(f"Device with serial number {serial_number} not found.")
        else:
            selected_device = connected_devices[0]
            serial_number = selected_device.get_info(rs.camera_info.serial_number)

        print(f"Using RealSense device with serial number: {serial_number}")
        
        self.pipeline = rs.pipeline()
        config = rs.config()
        config.enable_device(serial_number)

        config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)

        profile = self.pipeline.start(config)
        
        # Get intrinsics for depth stream
        color_stream = profile.get_stream(rs.stream.color).as_video_stream_profile()
        intrinsics = color_stream.get_intrinsics()
        print("Color Intrinsics:", intrinsics)

        print("RealSense stream started")
        return self.pipeline


    def get_image_from_stream(self, frame_index=0):
        """Get an image from the RealSense camera stream."""
        if not self.pipeline:
            return None
        
        for i in range(20):
            # Wait for a coherent pair of frames: depth and color
            try:
                frames = self.pipeline.wait_for_frames(5000)
                break
            except RuntimeError as e:
                print(f"Error waiting for frames: {e}")
                continue
        if frames is None:
            return None
        color_frame = frames.get_color_frame()
        if color_frame is None:
            return None
        color_image = np.asanyarray(color_frame.get_data())
        return color_image
    
    # exit the stream
    def stop_stream(self):
        """Stop the RealSense camera stream."""
        if self.pipeline:
            self.pipeline.stop()
            print("RealSense stream stopped")
        else:
            print("No RealSense pipeline to stop.")

    def get_intrinsics(self):
        """Get the camera intrinsics."""
        if not self.pipeline:
            return None
        profile = self.pipeline.get_active_profile()
        color_stream = profile.get_stream(rs.stream.color).as_video_stream_profile()
        intrinsics = color_stream.get_intrinsics()
        intrinsics = {
            "fx": intrinsics.fx,
            "fy": intrinsics.fy,
            "ppx": intrinsics.ppx,
            "ppy": intrinsics.ppy,
            "k1": intrinsics.coeffs[0],
            "k2": intrinsics.coeffs[1],
            "p1": intrinsics.coeffs[2],
            "p2": intrinsics.coeffs[3],
            "k3": intrinsics.coeffs[4],

        }
        return intrinsics
    
    def get_aligned_rgbd(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[float]]:
        try:
            frames = self.pipeline.wait_for_frames()
            align = rs.align(rs.stream.color)
            aligned_frames = align.process(frames)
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

class KalibrDetector:
    """
    A custom detector for Kalibr calibration targets.
    This detector can be adapted for AprilTag, checkerboard, or CircleGrid targets.
    """

    def __init__(
        self, target_type=None, target_params=None, camera_matrix=None, dist_coeffs=None
    ):
        """
        Initialize the detector

        Args:
            target_type: Type of calibration target ("checkerboard", "aprilgrid", "circlegrid")
            target_params: Parameters for the specified target type
            camera_matrix: 3x3 camera intrinsic matrix
            dist_coeffs: Camera distortion coefficients
        """
        self.target_type = target_type
        self.camera_matrix = camera_matrix
        self.dist_coeffs = dist_coeffs
        self.target_params = target_params

        # Initialize detector specific components
        if target_type == "aprilgrid":
            self._initialize_apriltag_detector()

    def _initialize_apriltag_detector(self):
        """Initialize AprilTag detector"""
        try:
            import apriltag

            options_dict = {
                "families": "tag36h11",
                "border": 1,
                "nthreads": 4,
                "quad_decimate": 1.0,
                "quad_sigma": 0.0,
                "refine_edges": 1,
                "decode_sharpening": 0.25,
                "debug": 0,
            }
            options = apriltag.DetectorOptions(
                options_dict["families"],
                options_dict["border"],
                options_dict["nthreads"],
                options_dict["quad_decimate"],
                options_dict["quad_sigma"],
                options_dict["refine_edges"],
                options_dict["decode_sharpening"],
                options_dict["debug"],
            )

            self.apriltag_detector = apriltag.Detector(options=options)
        except ImportError:
            print(
                "Warning: apriltag module not found. AprilTag detection will not work."
            )
            self.apriltag_detector = None

    def detect(self, image):
        """
        Detect the calibration target in the provided image

        Args:
            image: Input image (grayscale or color)

        Returns:
            detected: Boolean indicating if target was detected
            corners: List of detected corner points
            ids: IDs for each detected corner (for AprilTags)
        """
        # Ensure image is grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        detected = False
        corners = []
        ids = None

        if self.target_type == "aprilgrid" and self.apriltag_detector is not None:
            # Detect AprilTags
            detections = self.apriltag_detector.detect(gray)

            if len(detections) > 3:
                detected = True
                ids = []

                # Extract corners and IDs
                for det in detections:
                    # Get tag ID
                    tag_id = det.tag_id
                    ids.append(tag_id)

                    # Get corner coordinates (clockwise from top-left)
                    tag_corners = det.corners.astype(np.float32)
                    corners.append(tag_corners)

                # Convert to numpy array
                corners = np.array(corners, dtype=np.float32)
                ids = np.array(ids, dtype=np.int32)

        return detected, corners, ids

    def pose_estimation(self, corners, ids=None, image=None, index=None):
        """
        Estimate the pose (rotation and translation) of the calibration target
        relative to the camera. Requires camera matrix and distortion coefficients.

        Args:
            corners: Detected corner points
            ids: IDs for each detected corner (for AprilTags)

        Returns:
            success: Boolean indicating if pose estimation was successful
            rvec: Rotation vector
            tvec: Translation vector
            transformation_matrix: 4x4 transformation matrix from camera to board
        """
        if self.camera_matrix is None or self.dist_coeffs is None:
            print(
                "Camera matrix or distortion coefficients not provided. Cannot estimate pose."
            )
            return False, None, None, None

        # Initialize object points based on target type
        objp = None
        imgp = None

        if self.target_type == "aprilgrid" and ids is not None:
            objp, imgp = self._calculate_aprilgrid_points(corners, ids)
            
        if objp is None or imgp is None or len(objp) < 4 or len(imgp) < 4:
            print("Invalid points for pose estimation")
            return False, None, None, None

        # Ensure objp and imgp have the same number of points
        if len(objp) != len(imgp):
            print(f"Mismatch in point count: objp={len(objp)}, imgp={len(imgp)}")
            return False, None, None, None

        # Estimate pose
        try:
            success, rvec, tvec = cv2.solvePnP(
                objp,
                imgp,
                self.camera_matrix,
                self.dist_coeffs,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )

            if not success:
                return False, None, None, None

            # Convert rotation vector to rotation matrix
            rmat, _ = cv2.Rodrigues(rvec)

            # Create transformation matrix (4x4)
            transformation_matrix = np.eye(4)
            transformation_matrix[:3, :3] = rmat
            transformation_matrix[:3, 3] = tvec.flatten()
            return success, rvec, tvec, transformation_matrix

        except cv2.error as e:
            print(f"OpenCV error during pose estimation: {e}")
            return False, None, None, None

    def _calculate_aprilgrid_points(self, corners, ids):
        """Calculate object and image points for AprilGrid targets"""
        tag_size = self.target_params["tagSize"]  # Size of a tag (without border)
        tag_spacing = self.target_params[
            "tagSpacing"
        ]  # Spacing as a fraction of tag size
        tag_cols = self.target_params["tagCols"]  # Number of tags per row

        # Calculate the total spacing (distance between tag centers)
        # If tagSpacing = 0.3, then tags are separated by 0.3 * tagSize
        actual_spacing = tag_size * (1 + tag_spacing)

        # Create empty lists for object and image points
        objp = []
        imgp = []

        for i in range(len(ids)):
            tag_id = ids[i]  # Extract the tag ID value
            tag_corners = corners[i].reshape(4, 2)  # Get the 4 corners of this tag

            # Calculate tag position in the grid (bottom-left origin)
            row = tag_id // tag_cols  # Row 0 = bottom row
            col = tag_id % tag_cols  # Column 0 = leftmost column

            # Tag CENTER position in world coordinates (X-right, Y-up)
            tag_center_x = col * actual_spacing
            tag_center_y = row * actual_spacing

            # Top-left corner of the tag (world frame)
            tag_origin_x = tag_center_x
            tag_origin_y = tag_center_y + tag_size  # Y increases upwards

            # Corners in clockwise order from top-left (world frame)
            tag_corners_obj = np.array(
                [
                    [tag_origin_x, tag_origin_y, 0],  # Top-left
                    [tag_origin_x + tag_size, tag_origin_y, 0],  # Top-right
                    [
                        tag_origin_x + tag_size,
                        tag_origin_y - tag_size,
                        0,
                    ],  # Bottom-right
                    [tag_origin_x, tag_origin_y - tag_size, 0],  # Bottom-left
                ],
                dtype=np.float32,
            )
            # Add the points to our lists
            objp.extend(tag_corners_obj)
            imgp.extend(tag_corners)
        
        # Convert to numpy arrays
        objp = np.array(objp, dtype=np.float32)
        imgp = np.array(imgp, dtype=np.float32)
        return objp, imgp

    def draw_pose_axes(self, image, rvec, tvec, axis_length=0.1):
        """
        Draw 3D axes on the image to visualize the pose

        Args:
            image: Input image
            rvec: Rotation vector
            tvec: Translation vector
            axis_length: Length of the axes to draw

        Returns:
            image: Image with drawn axes
        """
        if self.camera_matrix is None or self.dist_coeffs is None:
            return image

        # Define axes points in 3D (origin, X, Y, Z)
        axis_points = np.float32(
            [[0, 0, 0], [axis_length, 0, 0], [0, axis_length, 0], [0, 0, axis_length]]
        )

        # Project 3D points to image plane
        imgpts, _ = cv2.projectPoints(
            axis_points, rvec, tvec, self.camera_matrix, self.dist_coeffs
        )

        imgpts = np.int32(imgpts).reshape(-1, 2)

        # Draw axes
        origin = tuple(imgpts[0])
        image = cv2.line(
            image, origin, tuple(imgpts[1]), (0, 0, 255), 3
        )  # X-axis (red)
        image = cv2.line(
            image, origin, tuple(imgpts[2]), (0, 255, 0), 3
        )  # Y-axis (green)
        image = cv2.line(
            image, origin, tuple(imgpts[3]), (255, 0, 0), 3
        )  # Z-axis (blue)

        return image

    def draw_detections(self, image, corners, ids=None):
        """
        Draw the detected calibration target on the image

        Args:
            image: Input image
            corners: Detected corner points
            ids: IDs for each detected corner (for AprilTags)

        Returns:
            image: Image with drawn detections
        """
        # Create a copy of the image to draw on
        output = image.copy()

        if self.target_type == "aprilgrid" and corners is not None:
            # Draw AprilTag detections
            if len(corners.shape) == 3:  # Multiple detections
                for i in range(corners.shape[0]):
                    # Draw the perimeter of the tag
                    points = corners[i].astype(np.int32).reshape((-1, 1, 2))
                    cv2.polylines(output, [points], True, (0, 255, 0), 2)

                    # Draw the tag ID
                    if ids is not None:
                        tag_id = ids[i]
                        center = np.mean(corners[i], axis=0).astype(int)
                        cv2.putText(
                            output,
                            str(tag_id),
                            tuple(center),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,
                            (0, 0, 255),
                            2,
                        )
            else:  # Single detection
                points = corners.astype(np.int32).reshape((-1, 1, 2))
                cv2.polylines(output, [points], True, (0, 255, 0), 2)

        return output

    def export_to_kalibr_yaml(self, output_path):
        """
        Export the detector configuration to a Kalibr-compatible YAML file

        Args:
            output_path: Path to save the YAML file
        """
        target_config = {}

        if self.target_type == "aprilgrid":
            target_config = {
                "target_type": "aprilgrid",
                "tagCols": self.target_params["tagCols"],
                "tagRows": self.target_params["tagRows"],
                "tagSize": self.target_params["tagSize"],
                "tagSpacing": self.target_params["tagSpacing"],
            }

        # Write to YAML file
        # create directory if it does not exist
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w") as f:
            yaml.dump(target_config, f, default_flow_style=False)

        print(f"Configuration saved to {output_path}")


class RobotInterface:
    """Interface for robot communication"""
    
    def __init__(self, robot_url):
        self.robot_url = robot_url
        self.robot = None
        
    def connect(self):
        """Connect to the robot"""
        print("Connecting to robot...")
        self.robot = RPCClient(self.robot_url)
        print("Connected to robot.")
        return self.robot
    
    def set_guiding_mode(self, enabled):
        """Set robot guiding mode"""
        if self.robot:
            return self.robot.call("set_guiding_mode", enabled)
        return None
    
    def get_pose_matrix(self):
        """Get robot pose matrix"""
        if self.robot:
            try:
                return np.array(self.robot.call("get_pose_matrix")['pose_matrix'])
            except Exception as e:
                print(f"Error getting robot pose: {e}")
                return None
        return None


class DataManager:
    """Handles data saving and management"""
    
    def __init__(self, args):
        self.args = args
        self.data_directory = "data/realsense_opposite/"
        os.makedirs(self.data_directory, exist_ok=True)
    
    def save_transformation_matrix(self, transformation_matrix, timestamp):
        """Save transformation matrix to file"""
        output_path = os.path.splitext(self.args.input)[0] + f"_transform_{timestamp}.npy"
        np.save(output_path, transformation_matrix)
    
    def save_robot_pose(self, pose, timestamp):
        """Save robot pose to file"""
        np.save(f"{self.data_directory}/pose_{int(timestamp)}.npy", pose, allow_pickle=True)
    
    def save_detection_result(self, image, frame_index):
        """Save detection result image"""
        output_path = os.path.splitext(self.args.input)[0] + f"_detected_{frame_index}.png"
        cv2.imwrite(output_path, image)
        # print(f"Detection result saved to {output_path}")


class KalibrCalibrationSystem:
    """Main system class that orchestrates the calibration process"""
    
    def __init__(self, config_path="conf/kalibr.yaml", camera="realsense"):
        self.args = OmegaConf.load(config_path)
        self.camera = None
        self.detector = None
        self.robot_interface = None
        self.data_manager = None
        self.previous_timestamp = 0
        
        self._initialize_components(camera)
    
    def _initialize_components(self,camera):
        """Initialize all system components"""
        # Initialize camera
        if self.args.camera == "orbbec":
            self.camera = OrbbecCamera()
        elif self.args.camera == "realsense":
            self.camera = RealSenseCamera()
        else:
            print(f"Unsupported camera type: {self.args.camera}. Defaulting to RealSense.")
        self.camera = RealSenseCamera()  # Can be changed to OrbbecCamera()
        
        # Initialize target parameters
        target_params = {}
        if self.args.target_type == "aprilgrid":
            if self.args.cols:
                target_params["tagCols"] = self.args.cols
            if self.args.rows:
                target_params["tagRows"] = self.args.rows
            if self.args.size:
                target_params["tagSize"] = self.args.size
            if self.args.tag_spacing:
                target_params["tagSpacing"] = self.args.tag_spacing

        # Construct camera matrix from fx, fy, cx and cy
        camera_matrix = np.array(
            [[self.args.fx, 0, self.args.cx], 
             [0, self.args.fy, self.args.cy], 
             [0, 0, 1]], dtype=np.float32
        )
        dist_coeffs = np.array([self.args.k1, self.args.k2, self.args.p1, self.args.p2], dtype=np.float32)
        
        # Create detector
        self.detector = KalibrDetector(
            self.args.target_type,
            target_params if target_params else None,
            camera_matrix=camera_matrix,
            dist_coeffs=dist_coeffs,
        )
        
        # Initialize robot interface
        robot_url = "http://172.29.4.15:8079/RPC2"
        self.robot_interface = RobotInterface(robot_url)
        
        # Initialize data manager
        self.data_manager = DataManager(self.args)
        
        print(f"System initialized with target type: {self.args.target_type}")
    
    def run_calibration(self):
        """Main calibration loop"""
        # Export configuration to YAML
        self.detector.export_to_kalibr_yaml(self.args.output_yaml)
        
        # Initialize camera stream
        self.camera.initialize_stream("244222071045")
        
        # Connect to robot
        self.robot_interface.connect()
        print(self.robot_interface.set_guiding_mode(True))
        
        try:
            for i in range(100000):
                self._process_frame(i,self.robot_interface.robot)
        finally:
            # Cleanup
            self.camera.stop_stream()
    
    def _process_frame(self, frame_index,robot):
        """Process a single frame"""
        cv2.waitKey(1)
        # print(f"Processing frame {frame_index}")
        
        # Get image from camera
        image = self.camera.get_image_from_stream(frame_index)
        # cv2.imshow("Image", image)
        # cv2.waitKey(1)
        # increase contrast for apriltag detection
        image = cv2.convertScaleAbs(image, alpha=1.5, beta=0)
        if image is None:
            print("Error: Failed to retrieve image from camera stream")
            return
        
        # Detect targets
        detected, corners, ids = self.detector.detect(image)
        
        if detected:
            self._handle_detection(image, corners, ids, frame_index,robot)
        else:
            # print("No target detected in the image")
            pass
    
    def _handle_detection(self, image, corners, ids, frame_index,robot):
        """Handle successful target detection"""
        # print(f"Target detected with {len(corners)} corners")
        
        # Draw detections
        result = self.detector.draw_detections(image, corners, ids)
        
        # Estimate pose if camera matrix is available
        if self.detector.camera_matrix is not None:
            success, rvec, tvec, transformation_matrix = self.detector.pose_estimation(
                corners, ids, image, frame_index
            )
            
            if success:
                self._handle_successful_pose_estimation(
                    result, rvec, tvec, transformation_matrix, frame_index,robot
                )
            else:
                print("Pose estimation failed")
        
        if self.args.show:
            cv2.imshow("Detection Result", result)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
    
    def _handle_successful_pose_estimation(self, image, rvec, tvec, transformation_matrix, frame_index,robot):
        """Handle successful pose estimation"""
        
        # Draw pose axes
        result = self.detector.draw_pose_axes(image, rvec, tvec)
        
        # Get timestamp
        timestamp = int(time.time() * 100)
        
        # Save data if enough time has passed
        velocities = robot.call("get_joint_velocity")["joint_velocity"]
        stopped = np.all(np.abs(velocities) < 0.002)
        # if timestamp - self.previous_timestamp >= 1:
        if stopped and timestamp - self.previous_timestamp >= 1:
            pose = self.robot_interface.get_pose_matrix()
            if pose is not None:
                print(f"Robot pose: {pose}")
                print("Pose estimation successful")
                print("Translation vector (camera to board):")
                print(tvec)
                print("Rotation vector (camera to board):")
                print(rvec)
                print("Transformation matrix (camera to board):")
                print(transformation_matrix)
                self.data_manager.save_transformation_matrix(transformation_matrix, timestamp)
                self.data_manager.save_robot_pose(pose, timestamp)
                cv2.imshow("detection_result", result)
                cv2.waitKey(1)
            self.previous_timestamp = timestamp
        
        # Save result image
        self.data_manager.save_detection_result(result, frame_index)


def main():
    """Main entry point"""
    calibration_system = KalibrCalibrationSystem(config_path="conf/kalibr.yaml")
    calibration_system.run_calibration()


if __name__ == "__main__":
    main()