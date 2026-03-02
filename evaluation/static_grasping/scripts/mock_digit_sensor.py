"""
MockDigitSensor — drop-in replacement for `digit_interface.Digit` that serves
Tacto-rendered images instead of reading from USB hardware.

Implements the subset of the Digit API used by the Sparsh pipeline:
    - connect() / disconnect()
    - set_intensity() / set_resolution() / set_fps()
    - get_frame() / get_frame_safe()
    - info()

Also exposes class-level constants (STREAMS, LIGHTING_MAX) so that
`MultiDemoForceFieldData` can reference them on the instance.

Usage:
    from evaluation.static_grasping.scripts.mock_digit_sensor import MockDigitSensor

    mock = MockDigitSensor("MOCK_LEFT", width=320, height=240)
    mock.update_frame(tacto_bgr_image)   # push a new Tacto render
    frame = mock.get_frame_safe()         # Sparsh reads it here
"""

import threading
from typing import Optional

import cv2
import numpy as np


class MockDigitSensor:
    """
    Simulated DIGIT sensor backed by Tacto-rendered images.

    The pipeline calls `update_frame(bgr)` every iteration to push a new
    Tacto render.  Downstream consumers (MultiDemoForceFieldData) call
    `get_frame_safe()` / `get_frame()` and get back the latest image —
    no USB device required.
    """

    # Match digit_interface.Digit class constants
    STREAMS = {
        "VGA": {
            "resolution": {"width": 640, "height": 480},
            "fps": {"30fps": 30, "15fps": 15},
        },
        "QVGA": {
            "resolution": {"width": 320, "height": 240},
            "fps": {"60fps": 60, "30fps": 30},
        },
    }
    LIGHTING_MIN = 0
    LIGHTING_MAX = 15

    def __init__(
        self,
        serial: str = "MOCK_0000",
        name: Optional[str] = None,
        width: int = 320,
        height: int = 240,
    ):
        self.serial = serial
        self.name = name or f"MockDigit_{serial}"
        self._width = width
        self._height = height
        self._connected = False
        self._lock = threading.Lock()

        # Current frame buffer (BGR uint8, H x W x 3).
        # Initialized to a gray "no contact" image so the Sparsh warmup
        # loop (100 calls to get_digit_image) has something to return. #TODO: double check whether the seed is used in computation, if so, seed with backround
        self._frame: np.ndarray = (
            np.ones((height, width, 3), dtype=np.uint8) * 127
        )

    # ------------------------------------------------------------------ #
    #  Frame injection (called by the evaluation pipeline each iteration) #
    # ------------------------------------------------------------------ #

    def update_frame(self, bgr_image: np.ndarray) -> None:
        """
        Push a new Tacto-rendered frame into the mock sensor.

        Args:
            bgr_image: BGR uint8 image, any resolution.
                       Will be resized to match the sensor's configured
                       resolution if dimensions differ.
        """
        if bgr_image.shape[:2] != (self._height, self._width):
            bgr_image = cv2.resize(bgr_image, (self._width, self._height))
        with self._lock:
            self._frame = bgr_image.copy()

    # ------------------------------------------------------------------ #
    #  digit_interface.Digit–compatible API                               #
    # ------------------------------------------------------------------ #

    def connect(self) -> None:
        self._connected = True

    def disconnect(self) -> None:
        self._connected = False

    def set_intensity(self, intensity: int) -> int:
        return intensity

    def set_resolution(self, resolution: dict) -> None:
        """Accept both Digit.STREAMS["QVGA"] and raw {"width": …, "height": …}."""
        if "width" in resolution and "height" in resolution:
            self._width = resolution["width"]
            self._height = resolution["height"]
        elif "resolution" in resolution:
            self._width = resolution["resolution"]["width"]
            self._height = resolution["resolution"]["height"]

    def set_fps(self, fps: int) -> None:
        pass  # no-op for simulated sensor

    def get_frame(self, transpose: bool = False) -> np.ndarray:
        """Return the latest frame (BGR uint8)."""
        with self._lock:
            frame = self._frame.copy()
        if transpose:
            frame = cv2.transpose(frame)
        return frame

    def get_frame_safe(self) -> np.ndarray:
        """Same as get_frame(); never fails since there is no hardware."""
        return self.get_frame()

    def info(self) -> str:
        return (
            f"MockDigitSensor(serial={self.serial}, "
            f"res={self._width}x{self._height})"
        )
