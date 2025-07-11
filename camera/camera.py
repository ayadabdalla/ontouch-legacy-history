from typing import Optional, Tuple
import sys
try:
    import pyrealsense2 as rs
except ImportError:
    print("Error: pyrealsense2 not installed. Please install with: pip install pyrealsense2")
    sys.exit(1)
import cv2
import numpy as np
from pyorbbecsdk import Config, OBError, OBSensorType, OBFormat, Pipeline, FrameSet, VideoStreamProfile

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
    
    def initialize_stream(self, serial_number=None, cfg=None,expose=False):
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

        config.enable_stream(rs.stream.color, cfg.width, cfg.height, rs.format.bgr8, cfg.fps)
        config.enable_stream(rs.stream.depth, cfg.width, cfg.height, rs.format.z16, cfg.fps)

        # increase exposure and gain for better image quality
        if expose:
            color_sensor = selected_device.first_color_sensor()
            if color_sensor:
                color_sensor.set_option(rs.option.exposure, 400)
                color_sensor.set_option(rs.option.gain, 16)
            else:            
                print("No color sensor found on the device. Using default settings.")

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