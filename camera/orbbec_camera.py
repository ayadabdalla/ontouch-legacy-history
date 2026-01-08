# camera/orbbec_camera.py
# Modular Orbbec camera wrapper

import cv2
import numpy as np
from typing import Optional, Tuple

from pyorbbecsdk import (
    Config, OBError, OBSensorType, OBFormat, FrameSet,
    Pipeline, AlignFilter, OBStreamType
)
from utils.orbbec_utils import frame_to_bgr_image
from camera.camera import CameraInterface, CameraIntrinsics



class OrbbecCamera(CameraInterface):
    """Orbbec camera implementation"""
    # depth range thresholds (in millimeters)
    MIN_DEPTH = 20
    MAX_DEPTH = 10000
    _intrinsics_dict = {
            'fx': 1124.38, 'fy': 1123.93, 'cx': 951.31, 'cy': 543.694,
            'k1': 0.0, 'k2': 0.0, 'p1': 0.0, 'p2': 0.0, 'k3': 0.0
        }

    def initialize_stream(self, serial_number=None,enable_sync: bool = True, cfg=None,expose=False):
        # self.camera.initialize_stream(serial_number=self.args.serial, cfg=self.args, expose=self.args.exposure)

        """Initialize streams, cache depth scale and alignment filter."""
        config = Config()
        self.pipeline = Pipeline()

        # color stream setup
        profiles = self.pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR)

        color_profile = profiles.get_default_video_stream_profile()


        # depth stream setup
        depth_profile = self.pipeline.get_stream_profile_list(OBSensorType.DEPTH_SENSOR).get_default_video_stream_profile()

        config.enable_stream(color_profile)
        config.enable_stream(depth_profile)

        # optional frame sync
        if enable_sync:
            self.pipeline.enable_frame_sync()

        self.pipeline.start(config)
        self.align_filter = AlignFilter(align_to_stream=OBStreamType.COLOR_STREAM)

        print("Orbbec stream started")
        return self.pipeline

    def _warmup_frames(self, count: int = 20, timeout_ms: int = 100):
        """Discard initial frames for sensor stability."""
        for _ in range(count):
            self.pipeline.wait_for_frames(timeout_ms)

    def get_image_from_stream(self, frame_index: int = 0) -> Optional[np.ndarray]:
        """Grab a single color image, applying warm-up on first call."""
        if not hasattr(self, 'pipeline') or self.pipeline is None:
            return None

        if frame_index == 0:
            self._warmup_frames()
            frames = self.pipeline.wait_for_frames(5000)
        else:
            frames = self.pipeline.wait_for_frames(1000)

        if frames is None:
            print("No frames received from Orbbec camera")
            return None

        c = frames.get_color_frame()
        if c is None:
            print("No color frame available in the frameset")
            return None

        fmt = c.get_format() #to check the format of frames, if compressed or decompressed
        print(f"Got color frame from Orbbec camera: {fmt}, size=({c.get_width()}x{c.get_height()})")

        data = np.frombuffer(c.get_data(), dtype=np.uint8)

        if fmt == OBFormat.MJPG:
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        elif fmt == OBFormat.Y8:
            img = data.reshape((c.get_height(), c.get_width(), 2))
            img = cv2.cvtColor(img, cv2.COLOR_YUV2BGR_YUYV)
        else:
            img = data.reshape((c.get_height(), c.get_width(), 3))
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

        if img is None:
            print("Failed to decode image")
            return None

        cv2.imshow("Orbbec Color Frame", img)
        cv2.waitKey(1)
        print(f"Captured Orbbec color image with shape: {img.shape}")
        return img


    def get_aligned_rgbd(
        self, timeout_ms: int = 100
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Return (BGR, float32 depth) with scale and range filtering applied."""
        if not hasattr(self, 'pipeline') or self.pipeline is None:
            return None, None, None

        frames  = self.pipeline.wait_for_frames(timeout_ms)
        if frames is None:
            return None, None, None
        if frames.get_color_frame() is None or frames.get_depth_frame() is None:
            return None, None, None
 
        # align depth to color
        aligned = self.align_filter.process(frames).as_frame_set()
        c = aligned.get_color_frame()
        d = aligned.get_depth_frame()
        if c is None or d is None:
            return None, None, None
        # depth_scale = 1000 # TODO::get from device if possible, currently api returns the value 1
        depth_scale = d.get_depth_scale()
        # print(f"Orbbec depth scale: {depth_scale}")

        # color conversion
        color = frame_to_bgr_image(c)

        # raw depth buffer to float32 and scale
        h, w = d.get_height(), d.get_width()
        # print(f"Depth frame size: ({w}x{h})")
        depth_raw = np.frombuffer(d.get_data(), dtype=np.uint16).reshape((h, w))
        depth = depth_raw.astype(np.float32) * depth_scale
        # breakpoint()
        # cv2.imshow("Orbbec Aligned Depth Frame.png", (depth / np.max(depth) * 255).astype(np.uint8))
        # print(depth)

        # threshold out-of-range
        depth = np.where(
            (depth > self.MIN_DEPTH) & (depth < self.MAX_DEPTH),
            depth,
            0
        )

        return color, depth, depth_scale

    def get_intrinsics(self) -> CameraIntrinsics:
        return CameraIntrinsics(**self._intrinsics_dict)
    
    def stop_stream(self):
        """Stop the Orbbec camera stream."""
        if hasattr(self, 'pipeline') and self.pipeline is not None:
            try:
                self.pipeline.stop()
                print("Orbbec stream stopped")
            except OBError as e:
                print(f"Error stopping Orbbec pipeline: {e}")
        else:
            print("No Orbbec pipeline to stop.")
