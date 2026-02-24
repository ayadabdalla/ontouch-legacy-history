"""
Offline SAM2 predictor with a single click prompt on the first frame.

Config is loaded from configs/run_sam2_offline.yaml (next to this script).
Any field can be overridden on the command line with key=value syntax:

    python run_sam2_offline.py input=/data/frames
    python run_sam2_offline.py input=/data/frames point=[320,240] save_overlays=false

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
class ClickPrompt:
    """Show an image in a window and collect one mouse click (x, y)."""

    def __init__(self):
        self.point: tuple[int, int] | None = None

    def _on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.point = (x, y)
            cv2.drawMarker(
                param, (x, y), (0, 255, 0),
                markerType=cv2.MARKER_CROSS, markerSize=20, thickness=2
            )
            cv2.imshow("Click to set prompt  (Enter to confirm, q to quit)", param)

    def get_point(self, frame: np.ndarray) -> tuple[int, int] | None:
        """Open window, wait for one click + confirmation, return (x, y) or None."""
        display = frame.copy()
        title = "Click to set prompt  (Enter to confirm, q to quit)"
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(title, self._on_mouse, display)
        cv2.imshow(title, display)

        while True:
            key = cv2.waitKey(30) & 0xFF
            if key == ord("q"):
                cv2.destroyAllWindows()
                return None
            if key in (13, ord(" ")):  # Enter or Space
                cv2.destroyAllWindows()
                return self.point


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

    def prompt_from_click(self, frame_bgr: np.ndarray) -> tuple[int, int] | None:
        """Open an interactive window and return the clicked (x, y) or None."""
        clicker = ClickPrompt()
        point = clicker.get_point(frame_bgr)
        if point is None:
            print("No point selected — aborting.")
        else:
            print(f"Prompt point: {point}")
        return point

    def run(
        self,
        input_path: str,
        point_xy: tuple[int, int],
        obj_id: int = 1,
        prompt_frame_idx: int = 0,
    ) -> dict[int, np.ndarray]:
        """
        Propagate segmentation through the whole video/directory.

        Returns
        -------
        masks : dict[frame_idx -> H×W uint8 binary mask]
        """
        x, y = point_xy
        points = np.array([[x, y]], dtype=np.float32)
        labels = np.array([1], dtype=np.int32)  # 1 = foreground

        with torch.inference_mode():
            inference_state = self.predictor.init_state(video_path=input_path)
            self.predictor.reset_state(inference_state)

            self.predictor.add_new_points_or_box(
                inference_state,
                frame_idx=prompt_frame_idx,
                obj_id=obj_id,
                points=points,
                labels=labels,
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
# Entry point
# ──────────────────────────────────────────────────────────────────────────────
def main():
    cfg_path = Path(__file__).parent / "configs" / "run_sam2_offline.yaml"
    cfg = OmegaConf.load(cfg_path)
    cfg = OmegaConf.merge(cfg, OmegaConf.from_cli())
    OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)  # validates required fields

    predictor = SAM2OfflinePredictor(model_cfg=cfg.config, checkpoint=cfg.checkpoint)
    if cfg.point is not None:
        point_xy = tuple(cfg.point)
        print(f"Using provided point: {point_xy}")
    else:
        prompt_frame = read_frame_at(cfg.input, cfg.prompt_frame)
        point_xy = predictor.prompt_from_click(prompt_frame)
        if point_xy is None:
            sys.exit(1)

    masks = predictor.run(cfg.input, point_xy, prompt_frame_idx=cfg.prompt_frame)

    frame_paths = load_frame_paths(cfg.input) if Path(cfg.input).is_dir() else []

    save_masks(masks, frame_paths, cfg.output)
    if cfg.save_overlays and frame_paths:
        save_overlays(masks, frame_paths, cfg.output)


if __name__ == "__main__":
    main()
