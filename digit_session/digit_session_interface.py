import cv2
import time
import hashlib
import traceback

# Optional: better hotplug detection on Linux
try:
    import pyudev
    HAS_PYUDEV = True
except Exception:
    HAS_PYUDEV = False

from digit_interface import DigitHandler, Digit

RECONNECT_BASE_DELAY = 0.5   # seconds
RECONNECT_MAX_DELAY  = 5.0   # seconds
STALE_WINDOW_SEC     = 1.0   # if frame content unchanged for this long, treat as stale
FRAME_NONE_BUDGET    = 5     # tolerate this many None frames before forcing reconnect

def frame_fingerprint(frame):
    """Cheap hash to detect 'stuck' frames (same bytes repeatedly)."""
    try:
        # Assume frame is a numpy array
        return hashlib.sha1(frame.view(memoryview)).hexdigest()
    except Exception:
        try:
            return hashlib.sha1(frame.tobytes()).hexdigest()
        except Exception:
            # last resort: shape + sum
            import numpy as np
            return f"{getattr(frame, 'shape', None)}-{np.sum(frame)}"

class DigitStream:
    def __init__(self, serial: str, name: str):
        self.serial = serial
        self.name = name
        self.d = None
        self._last_fp = None
        self._last_change_t = 0.0
        self._none_budget = FRAME_NONE_BUDGET
        self._ctx = None
        if HAS_PYUDEV:
            try:
                self._ctx = pyudev.Context()
            except Exception:
                self._ctx = None
        self._reconnect_with_backoff()

    def _connect_first_time(self):
        self.d = Digit(self.serial)
        self.d.connect()
        self._last_fp = None
        self._last_change_t = time.monotonic()
        self._none_budget = FRAME_NONE_BUDGET
        print(f"[{self.name}] Connected.")

    def _usb_device_present(self):
        """Best-effort check via udev by serial number."""
        if not self._ctx:
            return True  # no pyudev; assume maybe present, keep trying
        for dev in self._ctx.list_devices(subsystem='usb', DEVTYPE='usb_device'):
            if dev.get('ID_SERIAL_SHORT') == self.serial or dev.get('SERIAL_SHORT') == self.serial:
                return True
        return False

    def _reconnect_with_backoff(self):
        delay = RECONNECT_BASE_DELAY
        attempt = 1
        while True:
            try:
                if not self._usb_device_present():
                    # Wait until the device enumerates again
                    print(f"[{self.name}] Waiting for USB device {self.serial} to reappear…")
                    time.sleep(0.5)
                    continue

                # Fresh object is often the only reliable recovery
                self.d = Digit(self.serial)
                self.d.connect()
                self._last_fp = None
                self._last_change_t = time.monotonic()
                self._none_budget = FRAME_NONE_BUDGET
                print(f"[{self.name}] Reconnected after {attempt} attempt(s).")
                return
            except Exception as e:
                print(f"[{self.name}] Reconnect attempt {attempt} failed: {e}")
                time.sleep(delay)
                delay = min(delay * 1.8, RECONNECT_MAX_DELAY)
                attempt += 1

    def get_frame_safe(self):
        """
        Try to grab a fresh frame. If the device dropped or is stuck,
        auto-reconnect and try again once. Returns None if still failing.
        """
        try:
            frame = self.d.get_frame()
            if frame is None:
                self._none_budget -= 1
                if self._none_budget <= 0:
                    raise RuntimeError("Too many None frames")
                return None
            self._none_budget = FRAME_NONE_BUDGET

            # Stale-frame detection
            fp = frame_fingerprint(frame)
            now = time.monotonic()
            if fp != self._last_fp:
                self._last_fp = fp
                self._last_change_t = now
            else:
                if (now - self._last_change_t) > STALE_WINDOW_SEC:
                    raise RuntimeError("Stale frame stream (unchanged for window)")
            return frame

        except Exception:
            print(f"[{self.name}] Stream error; attempting reconnect…")
            traceback.print_exc()
            # Best-effort disconnect
            try:
                if hasattr(self.d, "disconnect"):
                    self.d.disconnect()
            except Exception:
                pass

            self._reconnect_with_backoff()

            # one retry after reconnect
            try:
                frame = self.d.get_frame()
                if frame is None:
                    return None
                self._last_fp = frame_fingerprint(frame)
                self._last_change_t = time.monotonic()
                self._none_budget = FRAME_NONE_BUDGET
                return frame
            except Exception:
                traceback.print_exc()
                return None