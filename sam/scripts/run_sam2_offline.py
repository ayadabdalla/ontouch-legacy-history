"""
Runs SAM2 video segmentation offline on a directory of RGB frames or a video
file. The user clicks a single foreground point on a chosen prompt frame; SAM2
propagates the segmentation mask through the entire sequence without further
interaction.

If the object is lost (mask area drops below ``loss_threshold`` pixels), the
script pauses, displays the first lost frame, and invites the user to click a
new foreground point to re-initialize tracking. SAM2 is then re-run with all
accumulated prompts (original + recovery points) so the full sequence is
re-tracked in one pass. This loop repeats until no more lost frames remain or
the user presses Q to skip further recovery.

Input
-----
- A directory of RGB image files (JPG/PNG/BMP/TIFF) or a video file
  (MP4/AVI/MOV/MKV), specified via ``cfg.input``.
- A single (x, y) foreground click on the prompt frame, either provided
  directly in the config (``cfg.point``) or collected interactively.

Output
------
- Binary segmentation masks saved as ``<frame_stem>_mask.png`` (pixel value
  255 = object, 0 = background) in ``cfg.output``.
- Optional colour-overlay images written to ``cfg.output/overlays/`` when
  ``cfg.save_overlays`` is true (input-frame images only).

Config is loaded from configs/run_sam2_offline.yaml (next to this script).
Any field can be overridden on the command line with key=value syntax:

    python run_sam2_offline.py input=/data/frames
    python run_sam2_offline.py input=/data/frames point=[320,240] save_overlays=false
    python run_sam2_offline.py input=/data/frames loss_threshold=500

Click a point on the displayed first frame to set the foreground prompt.
Press 'q' or Enter to cancel / confirm after clicking.
Masks are saved as PNG files in the output directory.
"""

import os
import sys
from pathlib import Path

from omegaconf import OmegaConf

import cv2
import numpy as np
import torch


# ──────────────────────────────────────────────────────────────────────────────
# Interactive click helper
# ──────────────────────────────────────────────────────────────────────────────
Point = tuple[int, int, int]  # (x, y, label)  label: 1=foreground, 0=background


class ClickPrompt:
    """Show an image in a window and collect foreground/background clicks.

    Left-click  → foreground point (label 1, green marker).
    Right-click → background point (label 0, red marker).
    """

    _TITLE_INITIAL  = "L=foreground  R=background  |  Enter = confirm  Q = quit"
    _TITLE_RECOVERY = "Frame {idx}: L=fg  R=bg  Enter=reinit  |  S=skip occluded  Q=stop"

    # marker colours per label
    _COLOR = {1: (0, 255, 0), 0: (0, 0, 255)}  # green / red

    def __init__(self):
        self._points: list[Point] = []
        self._display: np.ndarray | None = None
        self._title: str = ""

    def _on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            label = 1
        elif event == cv2.EVENT_RBUTTONDOWN:
            label = 0
        else:
            return
        self._points.append((x, y, label))
        cv2.drawMarker(
            self._display, (x, y), self._COLOR[label],
            markerType=cv2.MARKER_CROSS, markerSize=20, thickness=2,
        )
        cv2.imshow(self._title, self._display)

    def _open(self, frame: np.ndarray, title: str):
        self._points = []
        self._display = frame.copy()
        self._title = title
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(title, self._on_mouse)
        cv2.imshow(title, self._display)

    def get_points(self, frame: np.ndarray) -> list[Point] | None:
        """Collect ≥1 clicks then Enter. Returns list of (x, y, label) or None if cancelled."""
        self._open(frame, self._TITLE_INITIAL)
        while True:
            key = cv2.waitKey(30) & 0xFF
            if key == ord("q"):
                cv2.destroyAllWindows()
                return None
            if key in (13, ord(" ")) and self._points:  # Enter or Space, need ≥1 click
                cv2.destroyAllWindows()
                return list(self._points)

    def get_recovery_action(
        self, frame: np.ndarray, frame_idx: int,
    ) -> tuple[str, list[Point]]:
        """
        Recovery prompt for a lost frame. Returns one of:
          ('reinit', [(x,y,label),...]) — ≥1 clicks then Enter: re-initialize tracking
          ('skip',   [])                — S pressed: save empty mask, continue
          ('stop',   [])                — Q pressed: stop and save accumulated masks
        """
        title = self._TITLE_RECOVERY.format(idx=frame_idx)
        self._open(frame, title)
        while True:
            key = cv2.waitKey(30) & 0xFF
            if key == ord("q"):
                cv2.destroyAllWindows()
                return ("stop", [])
            if key == ord("s"):
                cv2.destroyAllWindows()
                return ("skip", [])
            if key in (13, ord(" ")) and self._points:
                cv2.destroyAllWindows()
                return ("reinit", list(self._points))


# ──────────────────────────────────────────────────────────────────────────────
# Frame loading helpers
# ──────────────────────────────────────────────────────────────────────────────
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}


def load_frame_paths(input_path: str) -> list[str]:
    """Return sorted list of frame file paths from a directory or video."""
    p = Path(input_path)
    if p.is_dir():
        paths = sorted(
            str(f) for f in p.iterdir() if f.suffix.lower() in IMAGE_EXTS
        )
        if not paths:
            raise ValueError(f"No images found in {p}")
        return paths
    if p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}:
        return []  # video file — handled via init_state
    raise ValueError(f"Input must be a directory or video file, got: {input_path}")


def read_frame_at(input_path: str, frame_idx: int) -> np.ndarray:
    """Read the frame at frame_idx as a BGR numpy array."""
    p = Path(input_path)
    if p.is_dir():
        paths = load_frame_paths(input_path)
        img = cv2.imread(paths[frame_idx])
        if img is None:
            raise IOError(f"Could not read {paths[frame_idx]}")
        return img
    cap = cv2.VideoCapture(str(p))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise IOError(f"Could not read frame {frame_idx} from {p}")
    return frame


# ──────────────────────────────────────────────────────────────────────────────
# Offline SAM2 predictor
# ──────────────────────────────────────────────────────────────────────────────
class SAM2OfflinePredictor:
    """
    Wraps SAM2's video predictor for offline (whole-video) inference.

    1. Call `prompt_from_click(first_frame_bgr)` to get a point from the user.
    2. Call `run(input_path, point_xy)` to propagate and collect masks.
    """

    def __init__(self, model_cfg: str, checkpoint: str):
        from sam2.build_sam import build_sam2_video_predictor
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.predictor = build_sam2_video_predictor(
            model_cfg, checkpoint, device=self.device
        )
        print(f"SAM2 video predictor loaded on {self.device}")

    def prompt_from_clicks(self, frame_bgr: np.ndarray) -> list[Point] | None:
        """Open an interactive window; collect ≥1 clicks. Returns list of (x, y, label) or None."""
        points = ClickPrompt().get_points(frame_bgr)
        if not points:
            print("No points selected — aborting.")
        else:
            fg = sum(1 for p in points if p[2] == 1)
            bg = len(points) - fg
            print(f"Prompt points: {fg} foreground, {bg} background.")
        return points

    def run(
        self,
        input_path: str,
        prompts: list[tuple[int, list[Point]]],
        obj_id: int = 1,
    ) -> dict[int, np.ndarray]:
        """
        Propagate segmentation through the whole video/directory.

        Parameters
        ----------
        prompts : list of (frame_idx, [(x, y, label), ...])
            One or more prompts, each with ≥1 clicks. label=1 foreground,
            label=0 background. Multiple prompts are used when tracking was
            re-initialized at later frames.

        Returns
        -------
        masks : dict[frame_idx -> H×W uint8 binary mask]
        """
        with torch.inference_mode():
            inference_state = self.predictor.init_state(video_path=input_path)
            self.predictor.reset_state(inference_state)

            for frame_idx, pts in prompts:
                self.predictor.add_new_points_or_box(
                    inference_state,
                    frame_idx=frame_idx,
                    obj_id=obj_id,
                    points=np.array([[x, y] for x, y, _ in pts], dtype=np.float32),
                    labels=np.array([lbl for _, _, lbl in pts], dtype=np.int32),
                )

            masks: dict[int, np.ndarray] = {}
            for out_frame_idx, out_obj_ids, out_mask_logits in self.predictor.propagate_in_video(
                inference_state
            ):
                for oid, logits in zip(out_obj_ids, out_mask_logits):
                    binary = (torch.sigmoid(logits) > 0.5).cpu().numpy().squeeze().astype(np.uint8)
                    masks[out_frame_idx] = binary

        return masks


# ──────────────────────────────────────────────────────────────────────────────
# Saving helpers
# ──────────────────────────────────────────────────────────────────────────────
def save_masks_npy(masks: dict[int, np.ndarray], output_dir: str, camera_name: str):
    """Append/update this camera's masks in segmentation_masks.npy.

    The file lives in the parent of output_dir and stores a dict:
        { camera_name: np.ndarray (N, H, W) uint8 }
    If the file already exists it is loaded first so other cameras are preserved.
    """
    npy_path = Path(output_dir).parent / "segmentation_masks.npy"
    sorted_frames = sorted(masks)
    masks_array = np.stack([masks[i] for i in sorted_frames])  # (N, H, W)

    data: dict = np.load(npy_path, allow_pickle=True) if npy_path.exists() else {}
    # convert to dict befpre accessing the numpy array by key
    data = data.item() if isinstance(data, np.ndarray) and data.dtype == object else dict(data)
    data[camera_name] = masks_array
    np.save(npy_path, data)
    print(f"Saved masks for '{camera_name}' ({len(sorted_frames)} frames, "
          f"shape {masks_array.shape}) → {npy_path}")



def save_masks(masks: dict[int, np.ndarray], frame_paths: list[str], output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    for idx, mask in sorted(masks.items()):
        stem = Path(frame_paths[idx]).stem if frame_paths else f"frame_{idx:06d}"
        cv2.imwrite(os.path.join(output_dir, f"{stem}_mask.png"), mask * 255)
    print(f"Saved {len(masks)} masks to {output_dir}")


def save_overlays(masks: dict[int, np.ndarray], frame_paths: list[str], output_dir: str):
    overlay_dir = os.path.join(output_dir, "overlays")
    os.makedirs(overlay_dir, exist_ok=True)
    color = (255, 200, 100)  # BGR light-blue
    for idx, mask in sorted(masks.items()):
        if not frame_paths:
            break
        frame = cv2.imread(frame_paths[idx])
        if frame is None:
            continue
        color_layer = np.zeros_like(frame)
        for c in range(3):
            color_layer[:, :, c] = np.where(mask > 0, color[c], 0)
        overlay = cv2.addWeighted(frame, 1.0, color_layer, 0.5, 0)
        stem = Path(frame_paths[idx]).stem
        cv2.imwrite(os.path.join(overlay_dir, f"{stem}_overlay.png"), overlay)
    print(f"Saved overlays to {overlay_dir}")


# ──────────────────────────────────────────────────────────────────────────────
# Loss detection
# ──────────────────────────────────────────────────────────────────────────────
def detect_lost_frames(
    masks: dict[int, np.ndarray],
    n_frames: int,
    min_area: int,
) -> list[int]:
    """Return frame indices where the mask area is at or below min_area (object lost).

    Set min_area=-1 to disable loss detection entirely.
    Set min_area=0 to flag only completely empty masks (area == 0).
    """
    if min_area < 0:
        return []
    return [
        i for i in range(n_frames)
        if masks.get(i) is None or int(masks[i].sum()) <= min_area
    ]


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────
def main():
    cfg_path = Path(__file__).parent.parent / "config" / "run_sam2_offline.yaml"
    cfg = OmegaConf.load(cfg_path)
    cfg = OmegaConf.merge(cfg, OmegaConf.from_cli())
    OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)  # validates required fields

    loss_threshold: int = OmegaConf.select(cfg, "loss_threshold", default=200)
    camera_name: str = OmegaConf.select(cfg, "camera_name", default=Path(cfg.input).name)

    predictor = SAM2OfflinePredictor(model_cfg=cfg.config, checkpoint=cfg.checkpoint)
    if cfg.point is not None:
        initial_points: list[Point] = [(*cfg.point, 1)]  # config point is always foreground
        print(f"Using provided point: {initial_points[0][:2]} (foreground)")
    else:
        prompt_frame_bgr = read_frame_at(cfg.input, cfg.prompt_frame)
        initial_points = predictor.prompt_from_clicks(prompt_frame_bgr)
        if not initial_points:
            sys.exit(1)

    frame_paths = load_frame_paths(cfg.input) if Path(cfg.input).is_dir() else []
    prompts: list[tuple[int, list[Point]]] = [(cfg.prompt_frame, initial_points)]
    accumulated_masks: dict[int, np.ndarray] = {}
    segment_start = 0  # first frame index to accept from the current run

    while True:
        print(f"\nRunning SAM2 with {len(prompts)} prompt(s)…")
        masks = predictor.run(cfg.input, prompts)

        n_frames = len(frame_paths) if frame_paths else (max(masks.keys()) + 1 if masks else 0)
        lost = detect_lost_frames(masks, n_frames, loss_threshold)
        new_lost = [f for f in lost if f > segment_start]

        if not new_lost:
            accumulated_masks.update({k: v for k, v in masks.items() if k >= segment_start})
            print(f"Tracking complete — {len(accumulated_masks)} total mask(s) accumulated.")
            break

        clicker = ClickPrompt()
        last_good_end = segment_start
        rerun = False
        done = False

        for first_lost in new_lost:
            # Accumulate good frames before this lost frame.
            accumulated_masks.update(
                {k: v for k, v in masks.items() if last_good_end <= k < first_lost}
            )

            lost_frame = read_frame_at(cfg.input, first_lost).copy()
            action, points = clicker.get_recovery_action(lost_frame, first_lost)

            if action == "stop":
                empty = np.zeros_like(next(iter(masks.values())))
                for i in range(first_lost, n_frames):
                    accumulated_masks[i] = empty
                print(f"Stopped at frame {first_lost} — "
                      f"{n_frames - first_lost} remaining frame(s) saved as empty masks.")
                done = True
                break
            elif action == "skip":
                empty = np.zeros_like(next(iter(masks.values())))
                accumulated_masks[first_lost] = empty
                last_good_end = first_lost + 1
                print(f"Skipped frame {first_lost} (empty mask saved).")
            elif action == "reinit":
                prompts.append((first_lost, points))
                segment_start = first_lost
                print(f"Re-initializing from frame {first_lost} with {len(points)} point(s).")
                rerun = True
                break

        if done:
            break
        if not rerun:
            # All lost frames were skipped — accept remaining good frames and finish.
            accumulated_masks.update({k: v for k, v in masks.items() if k >= last_good_end})
            print(f"All lost frames skipped — {len(accumulated_masks)} mask(s) total.")
            break

    save_masks(accumulated_masks, frame_paths, cfg.output)
    if cfg.save_overlays and frame_paths:
        save_overlays(accumulated_masks, frame_paths, cfg.output)
    if accumulated_masks:
        save_masks_npy(accumulated_masks, cfg.output, camera_name)


if __name__ == "__main__":
    main()
