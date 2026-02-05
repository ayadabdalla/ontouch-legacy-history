import cv2
import numpy as np
import os
import tempfile
from typing import List, Tuple, Optional

import torch
from sam3.model_builder import build_sam3_video_predictor


class SAM3Segmentator:
    """
    Streaming SAM3 segmentator with text prompt support.

    SAM3 uses a video predictor interface that requires a directory of frames.
    For streaming use, we maintain a temporary directory and update frames incrementally.
    """

    def __init__(self, text_prompt: str = "object"):
        """
        Initialize SAM3 segmentator.

        Args:
            text_prompt: Text description of object to segment (e.g., "strawberry", "cup")
        """
        self.text_prompt = text_prompt
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.video_predictor = None
        self.session_id: Optional[str] = None
        self.last_mask: Optional[np.ndarray] = None

        self.current_image = None
        self.current_frame_idx = 0

        # Temporary directory for frame storage (SAM3 requires directory input)
        self._temp_dir = None
        self._frame_paths = []

        self._initialize_sam3()

    def _initialize_sam3(self):
        """Initialize SAM3 video predictor."""
        try:
            self.video_predictor = build_sam3_video_predictor()
            print(f"SAM3 initialized for streaming on {self.device}")
        except Exception as e:
            print(f"Failed to initialize SAM3: {e}")

    def _ensure_temp_dir(self):
        """Ensure temporary directory exists for frame storage."""
        if self._temp_dir is None:
            self._temp_dir = tempfile.mkdtemp(prefix="sam3_frames_")
        return self._temp_dir

    def _save_frame_to_temp(self, frame: np.ndarray) -> str:
        """Save frame to temporary directory with sequential naming."""
        temp_dir = self._ensure_temp_dir()
        frame_path = os.path.join(temp_dir, f"frame_{self.current_frame_idx:06d}.png")
        cv2.imwrite(frame_path, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        self._frame_paths.append(frame_path)
        return frame_path

    def start_streaming_prompt(
        self,
        frame: np.ndarray,
        text_prompt: Optional[str] = None,
        points: Optional[List[Tuple[int, int]]] = None,
        labels: Optional[List[int]] = None,
        obj_id: int = 1
    ):
        """
        Initialize object tracking with text prompt.

        SAM3 uses text prompts instead of point prompts for initialization.
        Points/labels are ignored but kept for API compatibility with SAM2Segmentator.

        Args:
            frame: First RGB frame
            text_prompt: Text description of object to segment (overrides init prompt)
            points: Ignored (kept for API compatibility)
            labels: Ignored (kept for API compatibility)
            obj_id: Object ID for tracking
        """
        if text_prompt is not None:
            self.text_prompt = text_prompt

        self.current_image = frame.copy()
        self.current_frame_idx = 0

        # Reset temp directory for new session
        self._cleanup_temp_dir()

        # Save first frame
        self._save_frame_to_temp(frame)

        # Start SAM3 session
        try:
            response = self.video_predictor.handle_request(
                request=dict(
                    type="start_session",
                    resource_path=self._ensure_temp_dir()
                )
            )
            self.session_id = response["session_id"]

            # Add text prompt at first frame
            response = self.video_predictor.handle_request(
                request=dict(
                    type="add_prompt",
                    session_id=self.session_id,
                    frame_index=0,
                    text=self.text_prompt,
                )
            )

            # Extract mask from response
            if "outputs" in response and "out_binary_masks" in response["outputs"]:
                mask = response["outputs"]["out_binary_masks"][0]
                self.last_mask = mask.astype(np.uint8)

            self.current_frame_idx = 1

        except Exception as e:
            print(f"Failed to start SAM3 session: {e}")
            self.session_id = None

    def update_stream_frame(self, frame: np.ndarray, obj_id: int = 1) -> Tuple[Optional[np.ndarray], Optional[Tuple[int, int]]]:
        """
        Update and return overlaid segmentation for the next frame.

        Args:
            frame: RGB frame to segment
            obj_id: Object ID (kept for API compatibility)

        Returns:
            Tuple of (overlay_image, centroid) or (frame, None) on failure
        """
        if self.video_predictor is None or self.session_id is None:
            print("Streaming predictor not initialized.")
            return frame.copy(), None

        self.current_image = frame.copy()

        # Save frame to temp directory
        self._save_frame_to_temp(frame)

        # Close current session and start new one with updated frames
        # SAM3 requires re-initialization for new frames in streaming mode
        try:
            # Close old session
            self.video_predictor.handle_request(
                request=dict(
                    type="close_session",
                    session_id=self.session_id,
                )
            )

            # Start new session with all frames
            response = self.video_predictor.handle_request(
                request=dict(
                    type="start_session",
                    resource_path=self._ensure_temp_dir()
                )
            )
            self.session_id = response["session_id"]

            # Add text prompt at first frame
            self.video_predictor.handle_request(
                request=dict(
                    type="add_prompt",
                    session_id=self.session_id,
                    frame_index=0,
                    text=self.text_prompt,
                )
            )

            # Propagate to get masks for all frames
            outputs_per_frame = {}
            for response in self.video_predictor.handle_stream_request(
                request=dict(
                    type="propagate_in_video",
                    session_id=self.session_id,
                )
            ):
                outputs_per_frame[response["frame_index"]] = response["outputs"]

            # Get mask for current frame
            if self.current_frame_idx in outputs_per_frame:
                output = outputs_per_frame[self.current_frame_idx]
                if "out_binary_masks" in output:
                    mask = output["out_binary_masks"][0]
                    self.last_mask = mask.astype(np.uint8)
                else:
                    self.last_mask = None
            else:
                self.last_mask = None

        except Exception as e:
            print(f"Error updating SAM3 frame: {e}")
            self.last_mask = None

        self.current_frame_idx += 1

        # Generate overlay
        if self.last_mask is not None:
            overlay, centroid = self._overlay_mask_with_centroid(self.last_mask, frame)
            return overlay, centroid
        else:
            return frame.copy(), None

    def _overlay_mask_with_centroid(self, mask: np.ndarray, frame: np.ndarray, alpha: float = 0.5) -> Tuple[np.ndarray, Tuple[int, int]]:
        """
        Overlay light blue mask and draw centroid.

        Args:
            mask: Binary mask (H, W)
            frame: RGB frame
            alpha: Overlay transparency

        Returns:
            Tuple of (overlay_image, centroid_xy)
        """
        if mask is None:
            return frame.copy(), (0, 0)

        mask = mask.squeeze()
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
        Return the most recently computed binary mask (H×W uint8 array).

        Returns:
            Binary mask array or None if no mask has been generated
        """
        return self.last_mask

    def _cleanup_temp_dir(self):
        """Clean up temporary directory and reset frame tracking."""
        if self._temp_dir is not None and os.path.exists(self._temp_dir):
            import shutil
            try:
                shutil.rmtree(self._temp_dir)
            except Exception as e:
                print(f"Warning: Failed to cleanup temp dir: {e}")
        self._temp_dir = None
        self._frame_paths = []

    def close(self):
        """Close SAM3 session and cleanup resources."""
        if self.session_id is not None and self.video_predictor is not None:
            try:
                self.video_predictor.handle_request(
                    request=dict(
                        type="close_session",
                        session_id=self.session_id,
                    )
                )
            except Exception as e:
                print(f"Warning: Failed to close SAM3 session: {e}")
            self.session_id = None

        self._cleanup_temp_dir()

    def __del__(self):
        """Destructor to ensure cleanup."""
        self.close()
