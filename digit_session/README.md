# Digit Session

Robust streaming wrapper for the [DIGIT](https://github.com/facebookresearch/digit-interface) tactile sensor. Handles USB reconnects, stale-frame detection, and backoff-based recovery so the rest of the pipeline always gets a live frame — or `None` if the sensor is genuinely gone.

---

## Quick Start

```python
from digit_session.digit_session_interface import DigitStream

stream = DigitStream(serial="D20866", name="left")

while True:
    frame = stream.get_frame_safe()   # numpy (H, W, 3) BGR, or None on transient failure
    if frame is not None:
        # process frame
        pass
```

---

## Documentation

### Overview

`DigitStream` wraps a single DIGIT sensor and adds three resilience layers on top of `digit_interface.Digit`:

1. **Auto-reconnect with backoff** — on any exception (USB drop, OS enumeration race), the wrapper disconnects, waits for the USB device to re-appear via `pyudev` (optional), then reconnects with exponential backoff capped at 5 s.
2. **None-frame budget** — tolerates up to 5 consecutive `None` frames before treating the stream as broken and forcing a reconnect.
3. **Stale-frame detection** — hashes each frame; if the content is unchanged for more than 1 s the stream is considered stuck and a reconnect is triggered.

---

### Directory Structure

```
digit_session/
└── digit_session_interface.py    # DigitStream class
```

---

### Requirements

**Python packages:**
```
digit-interface
opencv-python
numpy
pyudev          # optional; enables USB device presence checks on Linux
```

---

### `DigitStream`

```python
DigitStream(serial: str, name: str)
```

Connects immediately on construction. Blocks until the first successful connection.

| Parameter | Description |
|-----------|-------------|
| `serial` | DIGIT serial number (e.g. `"D20866"`) |
| `name` | Human-readable label used in log messages (e.g. `"left"`) |

#### `get_frame_safe() → np.ndarray | None`

Returns the latest BGR frame. On stream error, attempts one reconnect and one retry. Returns `None` only if the retry also fails.

---

### Constants

| Constant | Default | Description |
|----------|---------|-------------|
| `RECONNECT_BASE_DELAY` | `0.5 s` | Initial backoff delay |
| `RECONNECT_MAX_DELAY` | `5.0 s` | Maximum backoff delay |
| `STALE_WINDOW_SEC` | `1.0 s` | Seconds of identical frames before reconnect |
| `FRAME_NONE_BUDGET` | `5` | Consecutive `None` frames tolerated before reconnect |
