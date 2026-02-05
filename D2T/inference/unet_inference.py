"""
Reusable UNet inference class for Depth-to-Touch prediction.

Loads a trained UNet checkpoint and provides methods to run inference
on single images, batches, or entire DataLoaders.
"""
from __future__ import annotations

from pathlib import Path
from typing import Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import utils as vutils

from D2T.models.unet import UNetSmall
from D2T.D2t_utils.unet_utils import ensure_dir


class UNetInference:
    """Reusable inference class for UNet Depth-to-Touch model."""

    def __init__(
        self,
        checkpoint_path: Union[str, Path],
        device: Union[str, torch.device, None] = None,
    ):
        """
        Initialize the inference class by loading a trained checkpoint.

        Args:
            checkpoint_path: Path to the trained model checkpoint (.pt file).
            device: Device to run inference on. If None, auto-selects CUDA if available.
        """
        self.checkpoint_path = Path(checkpoint_path)
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self._load_model()

    def _load_model(self) -> None:
        """Load the model from checkpoint."""
        ckpt = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)

        self.in_ch = ckpt.get("in_ch", 1)
        self.img_size = ckpt.get("img_size", [256, 256])
        self.epoch = ckpt.get("epoch", -1)

        self.model = UNetSmall(in_ch=self.in_ch, out_ch=3, base=64, bilinear=True)
        self.model.load_state_dict(ckpt["model"])
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        Run inference on a batch of depth images.

        Args:
            x: Input tensor of shape [B, C, H, W] with values in [0, 1].
               C should match the model's in_ch (1 for grayscale, 3 for colormap).

        Returns:
            Output tensor of shape [B, 3, H, W] with RGB predictions in [0, 1].
        """
        x = x.to(self.device)
        y_hat = self.model(x).clamp(0, 1)
        return y_hat

    @torch.no_grad()
    def predict_numpy(
        self,
        depth: np.ndarray,
        normalize: bool = True,
    ) -> np.ndarray:
        """
        Run inference on a numpy depth image.

        Args:
            depth: Input depth image as numpy array.
                   - If 2D [H, W]: treated as single-channel depth.
                   - If 3D [H, W, C]: treated as multi-channel (e.g., colormap).
            normalize: If True, normalizes input to [0, 1] range.

        Returns:
            RGB prediction as numpy array [H, W, 3] with values in [0, 255] (uint8).
        """
        # Handle input shape
        if depth.ndim == 2:
            depth = depth[..., np.newaxis]  # [H, W] -> [H, W, 1]

        # Normalize if needed
        if normalize:
            depth = depth.astype(np.float32)
            if depth.max() > 1.0:
                depth = depth / 255.0

        # Resize if needed
        h, w = depth.shape[:2]
        target_h, target_w = self.img_size
        if (h, w) != (target_h, target_w):
            depth = cv2.resize(depth, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
            if depth.ndim == 2:
                depth = depth[..., np.newaxis]

        # Convert to tensor [1, C, H, W]
        x = torch.from_numpy(depth).permute(2, 0, 1).unsqueeze(0).float()

        # Run inference
        y_hat = self.predict(x)

        # Convert back to numpy [H, W, 3] uint8
        output = y_hat[0].cpu().permute(1, 2, 0).numpy()
        output = (output * 255).clip(0, 255).astype(np.uint8)
        return output

    @torch.no_grad()
    def predict_loader(
        self,
        loader: torch.utils.data.DataLoader,
        output_dir: Union[str, Path, None] = None,
        save_panels: bool = True,
        limit: int = -1,
    ) -> Tuple[float, float]:
        """
        Run inference on an entire DataLoader.

        Args:
            loader: DataLoader yielding (x, y, meta) tuples.
            output_dir: If provided, saves predictions to this directory.
            save_panels: If True, also saves side-by-side panels [input | GT | pred].
            limit: Maximum number of samples to process. -1 for all.

        Returns:
            Tuple of (mean_l1_loss, mean_psnr) over the dataset.
        """
        import torch.nn.functional as F
        from D2T.D2t_utils.unet_utils import psnr

        if output_dir is not None:
            output_dir = Path(output_dir)
            pred_dir = output_dir / "predictions"
            ensure_dir(pred_dir)
            if save_panels:
                panel_dir = output_dir / "panels"
                ensure_dir(panel_dir)

        total_l1 = 0.0
        total_psnr = 0.0
        steps = 0
        saved = 0

        for batch_idx, batch in enumerate(loader):
            x, y, meta = batch
            x = x.to(self.device)
            y = y.to(self.device)

            y_hat = self.predict(x)

            # Compute metrics
            l1 = F.l1_loss(y_hat, y)
            batch_psnr = psnr(y_hat, y)
            total_l1 += l1.item()
            total_psnr += batch_psnr.item()
            steps += 1

            # Save outputs if requested
            if output_dir is not None:
                y_hat_cpu = y_hat.cpu()

                # Unpack meta
                if isinstance(meta, dict):
                    B = x.size(0)
                    metas = [
                        {k: (meta[k][i] if isinstance(meta[k], (list, tuple)) else meta[k]) for k in meta}
                        for i in range(B)
                    ]
                else:
                    metas = meta

                # Save individual predictions
                for i in range(y_hat_cpu.size(0)):
                    m = metas[i] if isinstance(metas, list) else {}
                    side = m.get("side", "?")
                    frame = m.get("frame_idx", saved)
                    fname = f"{saved:06d}_side-{side}_frame-{frame}.png"
                    vutils.save_image(y_hat_cpu[i], pred_dir / fname)
                    saved += 1
                    if 0 < limit <= saved:
                        break

                # Save panels
                if save_panels:
                    self._save_panel(batch_idx, x.cpu(), y.cpu(), y_hat_cpu, panel_dir)

            if 0 < limit <= saved:
                break

        return total_l1 / max(steps, 1), total_psnr / max(steps, 1)

    def _save_panel(
        self,
        batch_idx: int,
        x: torch.Tensor,
        y: torch.Tensor,
        y_hat: torch.Tensor,
        panel_dir: Path,
    ) -> None:
        """Save a side-by-side panel: [Depth(vis) | GT | Pred]."""
        x_vis = self._depth_to_turbo(x.clamp(0, 1))
        y = y.clamp(0, 1)
        y_hat = y_hat.clamp(0, 1)

        panels = torch.cat([x_vis, y, y_hat], dim=-1)  # [B, C, H, 3W]
        grid = vutils.make_grid(panels, nrow=4, padding=2)
        vutils.save_image(grid, panel_dir / f"batch_{batch_idx:05d}.png")

    @staticmethod
    def _depth_to_turbo(x: torch.Tensor) -> torch.Tensor:
        """Convert depth [B,1,H,W] to RGB [B,3,H,W] using Turbo colormap."""
        x = x.detach().cpu().clamp(0, 1)
        B, C, H, W = x.shape
        if C == 3:
            return x
        rgb_list = []
        for i in range(B):
            g = (x[i, 0].numpy() * 255.0).round().astype(np.uint8)
            bgr = cv2.applyColorMap(g, cv2.COLORMAP_TURBO)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            rgb_list.append(torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0)
        return torch.stack(rgb_list, dim=0)

    def __repr__(self) -> str:
        return (
            f"UNetInference(checkpoint='{self.checkpoint_path}', "
            f"device={self.device}, in_ch={self.in_ch}, img_size={self.img_size})"
        )
