import cv2
import numpy as np
import torch
from typing import List, Tuple, Optional


class CoTrackerSession:
    """
    Encapsulated, UI-friendly wrapper around CoTracker's online predictor.

    Responsibilities:
      - Lazy-load the CoTracker online model (from checkpoint or torch.hub)
      - Manage an interactive point selection UI (optional)
      - Maintain an internal sliding window of RGB frames and run online steps
      - Expose helpers to draw trajectories/points as overlays on RGB frames

    Notes:
      - All images are expected to be RGB numpy arrays (H, W, 3), uint8.
      - No OpenCV global windows are created unless using the click UI.
      - You can fully bypass the UI and feed queries programmatically via
        `set_queries()`.
    """

    def __init__(
        self,
        checkpoint: Optional[str] = None,
        device: Optional[str] = None,
        step: int = 2,
        click_window_title: str = "Click points (ENTER=start, BACKSPACE=undo)",
    ) -> None:
        self.checkpoint = checkpoint
        self.device = (
            device
            if device is not None
            else (
                "cuda"
                if torch.cuda.is_available()
                else ("mps" if torch.backends.mps.is_available() else "cpu")
            )
        )
        self.step = int(step)
        self.effective_step = int(step)
        self.click_window_title = click_window_title

        # model & state
        self.model = None
        self.window: List[np.ndarray] = []  # list of RGB frames
        self.queries: Optional[torch.Tensor] = None  # [1, N, 3] (t, x, y)
        self.is_first_step = True
        self.pred_tracks = None   # [1, T, N, 2]
        self.pred_visibility = None
        self.clicked_pts: List[Tuple[int, int]] = []
        self.active = False      # whether the online loop should run
        self.bound_camera: Optional[str] = None  # optional external binding

    # ------------------------ lifecycle ------------------------
    def ensure_loaded(self) -> None:
        """Load CoTracker online model lazily and synchronize step size."""
        if self.model is not None:
            return
        if self.checkpoint:
            from cotracker.predictor import CoTrackerOnlinePredictor
            self.model = CoTrackerOnlinePredictor(checkpoint=self.checkpoint)
        else:
            # lightweight hub fetch of the online variant
            self.model = torch.hub.load("facebookresearch/co-tracker", "cotracker3_online")
        self.model = self.model.to(self.device)
        # Try to enforce desired step on the model, then adopt whatever the model actually uses
        try:
            if hasattr(self.model, "step"):
                self.model.step = int(self.step)
            if hasattr(self.model.model, "window_len"):
                self.model.model.window_len = int(self.step * 2)
        except Exception:
            pass
        # Effective step the model will run with (guards against defaults like 8)
        self.effective_step = int(getattr(self.model, "step", self.step))
        self.step = self.effective_step

    def reset(self) -> None:
        self.active = False
        self.is_first_step = True
        self.window.clear()
        self.queries = None
        self.pred_tracks = None
        self.pred_visibility = None
        self.clicked_pts.clear()
        self.bound_camera = None

    # ------------------------ queries -------------------------
    def set_queries(self, points_xy: List[Tuple[int, int]], t: int = 0) -> None:
        """Programmatically set query points (in pixel coords) at time index t.

        Args:
            points_xy: list of (x, y) points in image coordinates.
            t: frame index w.r.t. the chunk you will feed next (usually 0).
        """
        if not points_xy:
            self.queries = None
            return
        self.queries = torch.tensor(
            [[[t, x, y] for (x, y) in points_xy]], dtype=torch.float, device=self.device
        )

    # ------------------------ ingestion -----------------------
    def ingest_frame(self, rgb_frame: np.ndarray) -> None:
        """Append a frame to the internal window and run a step if ready."""
        if rgb_frame is None:
            return
        self.window.append(rgb_frame.copy())
        if self.active and self.model is not None:
            need = 2 * self.step
            if len(self.window) >= need and (len(self.window) % self.step == 0):
                return self._process_step()

    def _process_step(self) -> None:
        if self.model is None:
            return
        need = 2 * self.step
        if len(self.window) < need:
            return
        frames = self.window[-need:]
        video_chunk = (
            torch.tensor(np.stack(frames), device=self.device)
            .float()
            .permute(0, 3, 1, 2)[None]  # (1, T, 3, H, W)
        )
        out = self.model(
            video_chunk,
            is_first_step=self.is_first_step,
            queries=self.queries,
        )
        self.pred_tracks, self.pred_visibility = out
        # After the first successful step, switch to continuation mode: clear queries
        # Some CoTracker online variants expect queries only on the first step. Keeping
        # them can lead to internal padding mismatches (e.g., step=8 vs Tprev=0).
        if self.is_first_step:
            self.queries = None
        self.is_first_step = False

        return self.pred_tracks, self.pred_visibility
    # ------------------------ drawing -------------------------
    def draw_overlays(self, image_rgb: np.ndarray) -> np.ndarray:
        """Return a copy of image_rgb with current tracks overlayed."""
        if self.pred_tracks is None or image_rgb is None:
            return image_rgb

        img = image_rgb.copy()
        h, w = img.shape[:2]
        tracks = self.pred_tracks  # [1, T, N, 2]
        vis = self.pred_visibility  # [1, T, N]
        t_idx = tracks.shape[1] - 1
        pts = tracks[0, t_idx].detach().cpu().numpy()
        vmask = (
            vis[0, t_idx].detach().cpu().numpy().astype(bool)
            if vis is not None
            else np.ones((pts.shape[0],), bool)
        )

        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        tail = min(20, tracks.shape[1])
        for n in range(pts.shape[0]):
            if not vmask[n]:
                continue
            tail_xy = tracks[0, max(0, t_idx - tail + 1) : t_idx + 1, n].detach().cpu().numpy()
            for k in range(1, tail_xy.shape[0]):
                p0 = tuple(np.round(tail_xy[k - 1]).astype(int))
                p1 = tuple(np.round(tail_xy[k]).astype(int))
                if 0 <= p0[0] < w and 0 <= p0[1] < h and 0 <= p1[0] < w and 0 <= p1[1] < h:
                    cv2.line(bgr, p0, p1, (0, 200, 255), 2)
            p = tuple(np.round(pts[n]).astype(int))
            if 0 <= p[0] < w and 0 <= p[1] < h:
                cv2.circle(bgr, p, 4, (0, 255, 0), -1)

        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    # ------------------------ UI helpers ----------------------
    def launch_click_ui_and_set_queries(self, first_frame_rgb: np.ndarray) -> bool:
        """
        Open a temporary OpenCV window to collect clicks and set queries.
        Returns True if queries were set and session can start, False otherwise.
        """
        if first_frame_rgb is None:
            return False

        ui_bgr = cv2.cvtColor(first_frame_rgb, cv2.COLOR_RGB2BGR).copy()
        title = self.click_window_title
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        cv2.imshow(title, ui_bgr)

        self.clicked_pts.clear()

        def _on_mouse(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                self.clicked_pts.append((x, y))
                cv2.circle(ui_bgr, (x, y), 4, (0, 255, 0), -1)
                cv2.imshow(title, ui_bgr)

        cv2.setMouseCallback(title, _on_mouse)

        # key loop for the small UI
        while True:
            key = cv2.waitKey(20) & 0xFF
            if key == 13:  # ENTER
                break
            elif key == 8:  # BACKSPACE
                if self.clicked_pts:
                    self.clicked_pts.pop()
                    ui_bgr[:] = cv2.cvtColor(first_frame_rgb, cv2.COLOR_RGB2BGR)
                    for (x, y) in self.clicked_pts:
                        cv2.circle(ui_bgr, (x, y), 4, (0, 255, 0), -1)
                    cv2.imshow(title, ui_bgr)
            elif key == 27:  # ESC
                cv2.destroyWindow(title)
                self.reset()
                return False

        cv2.destroyWindow(title)

        if not self.clicked_pts:
            # no points => do not start
            self.reset()
            return False

        self.set_queries(self.clicked_pts, t=0)
        return True

    # ------------------------ control -------------------------
    def start(self, bound_camera: Optional[str], seed_frame_rgb: Optional[np.ndarray]) -> None:
        """Bind to a camera (optional), seed with a frame (optional), and start."""
        self.ensure_loaded()
        self.reset()
        self.bound_camera = bound_camera
        if seed_frame_rgb is not None:
            self.window = [seed_frame_rgb.copy()]
        self.active = True

    def pause(self) -> None:
        self.active = False

    def resume(self) -> None:
        if self.model is not None:
            self.active = True

    # ------------------------ properties ----------------------
    @property
    def is_active(self) -> bool:
        return self.active

    @property
    def has_model(self) -> bool:
        return self.model is not None
