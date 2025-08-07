import cv2
import numpy as np
from typing import List, Tuple, Optional

from sam2.build_sam import build_sam2_camera_predictor
import torch

class SAM2Segmentator:
    """
    Streaming SAM2 segmentator with light blue overlay and centroid tracking.
    """

    def __init__(self, model_cfg: str = "sam2_hiera_large.yaml", checkpoint_path: str = None):
        self.model_cfg = model_cfg
        self.checkpoint_path = checkpoint_path
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.video_predictor = None
        self.last_mask: Optional[np.ndarray] = None

        self.current_image = None
        self.current_frame_idx = 0

        self._initialize_sam2()

    def _initialize_sam2(self):
        try:
            self.video_predictor = build_sam2_camera_predictor(self.model_cfg, self.checkpoint_path, device=self.device)
            print(f"SAM2 initialized for streaming on {self.device}")
        except Exception as e:
            print(f"Failed to initialize SAM2: {e}")

    def start_streaming_prompt(self, frame: np.ndarray, points: List[Tuple[int, int]], labels: List[int], obj_id: int = 1):
        """
        Initialize object tracking from user-defined prompt.
        """
        self.current_image = frame.copy()
        self.video_predictor.load_first_frame(frame)
        self.video_predictor.add_new_prompt(
            frame_idx=self.current_frame_idx,
            obj_id=obj_id,
            points=points,
            labels=labels
        )
        self.current_frame_idx += 1

    def update_stream_frame(self, frame: np.ndarray, obj_id: int = 1) -> Optional[np.ndarray]:
        """
        Update and return overlaid segmentation for the next frame.
        """
        if self.video_predictor is None:
            print("Streaming predictor not initialized.")
            return None

        self.current_image = frame.copy()
        
        self.current_frame_idx += 1

        # _,masks = self.video_predictor.track(frame)
        # if masks[0] is None:
        #     return frame.copy()

        # return self._overlay_mask_with_centroid(masks[0], frame)
    
        # get raw logits mask
        _, masks = self.video_predictor.track(frame)
        mask_logits = masks[0]
        if mask_logits is None:
            self.last_mask = None
            return frame.copy()

        # convert to binary numpy mask
        mask_bin = (torch.sigmoid(mask_logits) > 0.5).to(torch.uint8)
        mask_np = mask_bin.cpu().numpy().squeeze()
        self.last_mask = mask_np

        # overlay and return
        overlay, centroid = self._overlay_mask_with_centroid(masks[0], frame)
        return overlay, centroid

    def _overlay_mask_with_centroid(self, mask: np.ndarray, frame: np.ndarray, alpha: float = 0.5):
        """
        Overlay light blue mask and draw centroid.
        """
        if mask is None:
            return frame.copy()
        # convert to numpy array if not already
        # breakpoint()
        mask = (torch.sigmoid(mask) > 0.5).to(torch.uint8)

        if not isinstance(mask, np.ndarray):
            mask = mask.cpu().numpy()
        mask = mask.squeeze()
        # convert from mask logits to binary mask
        mask = (mask > 0.5).astype(np.uint8)

        # print(f"Mask shape: {mask.shape}")
        mask_uint8 = (mask * 255).astype(np.uint8)
        overlay = frame.copy()

        blue_color = (255, 200, 100)
        color_mask = np.zeros_like(frame, dtype=np.uint8)
        for c in range(3):
            color_mask[:, :, c] = np.where(mask_uint8 > 0, blue_color[c], 0)

        overlay = cv2.addWeighted(overlay, 1.0, color_mask, alpha, 0)

        # Centroid
        M = cv2.moments(mask_uint8)
        if M["m00"] > 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            cv2.drawMarker(overlay, (cx, cy), (255, 255, 255), markerType=cv2.MARKER_CROSS, markerSize=10, thickness=2)
        else:
            cx, cy = 0, 0
        return overlay, (cx, cy)
    
    def get_best_mask(self) -> Optional[np.ndarray]:
        """
        Return the most recently computed binary mask (H×W uint8 array), or None if
        no mask has been generated yet.
        """
        return self.last_mask