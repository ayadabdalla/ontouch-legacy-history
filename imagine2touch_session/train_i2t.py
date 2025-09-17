#!/usr/bin/env python3
"""
Train a Depth→Touch image translation model on the frames you visualized.

- Loads frames via DepthToTouchDataset (contact-filtered, rotated, normalized depth).
- Splits into train/val/test.
- Trains a small UNet to predict Digit RGB from depth input (1ch or 3ch Turbo).
- Saves best checkpoint + sample predictions each epoch.

Requirements (same as your viewer/dataset):
  python>=3.9, torch, torchvision, numpy, pillow, opencv-python, imageio

Usage (example):
  python train_depth2touch.py \
    --base /home/epon04yc/ontouch/data/recordings/pick_and_place/extracted_recording_1757674619 \
    --outdir ./runs/depth2touch_demo \
    --img-size 256 256 \
    --batch-size 16 --epochs 50 --use-colormap --require-both-contact

Notes:
- Ensure `depth_to_touch_dataset.py` (from the previous step) is importable.
- Set `--use-colormap` if your dataset returns Turbo 3ch inputs. Otherwise it uses 1ch depth.
- For stability, prefer image sizes divisible by 32 (e.g., 256, 288, 320).
"""
from __future__ import annotations
import argparse
import json
import math
import os
import random
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import utils as vutils

# ---------- import your dataset (make sure the file is in PYTHONPATH) ----------
from datasets.ontouch_dataset import DepthToTouchDataset


def parse_args():
    p = argparse.ArgumentParser(description="Train Depth→Touch model")
    p.add_argument("--base", type=str, required=True, help="Recording base folder")
    p.add_argument("--outdir", type=str, default="./runs/depth2touch", help="Output dir")
    p.add_argument("--img-size", type=int, nargs=2, metavar=("W", "H"), default=(256, 256))
    p.add_argument("--contact-max-m", type=float, default=0.04)
    p.add_argument("--far-clip-m", type=float, default=10.0)
    p.add_argument("--side", choices=["left", "right", "both"], default="both")
    p.add_argument("--require-both-contact", action="store_true", default=True)
    p.add_argument("--no-require-both-contact", dest="require_both_contact", action="store_false")
    p.add_argument("--use-colormap", action="store_true", help="Use 3-ch Turbo inputs from dataset")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-split", type=float, default=0.1)
    p.add_argument("--test-split", type=float, default=0.1)
    p.add_argument("--amp", action="store_true", help="Use mixed precision")
    p.add_argument("--save-every", type=int, default=1, help="Save samples every N epochs")
    p.add_argument("--max-train-steps", type=int, default=-1, help="Limit steps per epoch (debug)")
    p.add_argument("--vis-val-limit", type=int, default=32, help="Max validation samples to visualize per epoch (panels)")
    p.add_argument("--save-test-limit", type=int, default=-1, help="Limit number of test predictions to save (-1 = all)")
    return p.parse_args()


# ---------- Utilities ----------

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def psnr(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """PSNR for tensors in [0,1]. Returns scalar tensor (mean over batch)."""
    mse = F.mse_loss(x, y, reduction="none").mean(dim=(1, 2, 3))
    val = 20 * torch.log10(torch.tensor(1.0, device=x.device)) - 10 * torch.log10(mse + eps)
    return val.mean()


# ---------- Model (small UNet) ----------

class ConvBNReLU(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, k, s, p, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            ConvBNReLU(in_ch, out_ch),
            ConvBNReLU(out_ch, out_ch),
        )

    def forward(self, x):
        return self.block(x)


class UNetSmall(nn.Module):
    def __init__(self, in_ch: int = 1, out_ch: int = 3, base: int = 64, bilinear: bool = True):
        super().__init__()
        self.in_conv = DoubleConv(in_ch, base)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(base, base * 2))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(base * 2, base * 4))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(base * 4, base * 8))

        factor = 2 if bilinear else 1
        self.down4 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(base * 8, base * 16 // factor))

        if bilinear:
            self.up1 = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False))
            self.conv1 = DoubleConv(base * 16, base * 8 // factor)
            self.up2 = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False))
            self.conv2 = DoubleConv(base * 8, base * 4 // factor)
            self.up3 = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False))
            self.conv3 = DoubleConv(base * 4, base * 2 // factor)
            self.up4 = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False))
            self.conv4 = DoubleConv(base * 2, base)
        else:
            self.up1 = nn.ConvTranspose2d(base * 16 // factor, base * 8 // factor, 2, stride=2)
            self.conv1 = DoubleConv(base * 16, base * 8 // factor)
            self.up2 = nn.ConvTranspose2d(base * 8 // factor, base * 4 // factor, 2, stride=2)
            self.conv2 = DoubleConv(base * 8, base * 4 // factor)
            self.up3 = nn.ConvTranspose2d(base * 4 // factor, base * 2 // factor, 2, stride=2)
            self.conv3 = DoubleConv(base * 4, base * 2 // factor)
            self.up4 = nn.ConvTranspose2d(base * 2 // factor, base, 2, stride=2)
            self.conv4 = DoubleConv(base * 2, base)

        self.out_conv = nn.Conv2d(base, out_ch, kernel_size=1)

    def forward(self, x):
        x1 = self.in_conv(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        x = self.up1(x5)
        x = torch.cat([x, x4], dim=1)
        x = self.conv1(x)
        x = self.up2(x)
        x = torch.cat([x, x3], dim=1)
        x = self.conv2(x)
        x = self.up3(x)
        x = torch.cat([x, x2], dim=1)
        x = self.conv3(x)
        x = self.up4(x)
        x = torch.cat([x, x1], dim=1)
        x = self.conv4(x)
        x = self.out_conv(x)
        return torch.sigmoid(x)


# ---------- Paired augments (optional & simple) ----------
class PairedHFlip:
    def __init__(self, p: float = 0.5):
        self.p = p

    def __call__(self, x: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if random.random() < self.p:
            x = torch.flip(x, dims=[-1])
            y = torch.flip(y, dims=[-1])
        return x, y


# ---------- Training / Eval ----------

def save_sample_grid(epoch: int, x: torch.Tensor, y: torch.Tensor, y_hat: torch.Tensor, outdir: Path, limit: int = 8):
    outdir = outdir / "samples"
    ensure_dir(outdir)
    # Ensure everything is on CPU for grid ops
    x = x.detach().cpu().clamp(0, 1)
    y = y.detach().cpu().clamp(0, 1)
    y_hat = y_hat.detach().cpu().clamp(0, 1)

    n = min(x.size(0), limit)
    rows = []
    for i in range(n):
        xi = x[i]
        yi = y[i]
        pi = y_hat[i]
        if xi.size(0) == 1:  # 1ch -> 3ch for grid
            xi = xi.repeat(3, 1, 1)
        row = torch.cat([xi, yi, pi], dim=-2)  # vertical concat (H stacked): (C, 3*H, W)
        rows.append(row)
    grid = vutils.make_grid(torch.stack(rows, dim=0), nrow=4, padding=2)
    vutils.save_image(grid, outdir / f"epoch_{epoch:03d}.png")
    n = min(x.size(0), limit)
    # make pretty triplets stacked vertically per item
    rows = []
    for i in range(n):
        xi = x[i]
        yi = y[i]
        pi = y_hat[i]
        if xi.size(0) == 1:  # 1ch -> 3ch for grid
            xi = xi.repeat(3, 1, 1)
        row = torch.cat([xi, yi, pi], dim=-2)  # vertical concat (H stacked): (C, 3*H, W)
        rows.append(row)
    grid = vutils.make_grid(torch.stack(rows, dim=0), nrow=4, padding=2)
    vutils.save_image(grid, outdir / f"epoch_{epoch:03d}.png")
    n = min(x.size(0), limit)
    # make pretty triplets stacked vertically per item
    rows = []
    for i in range(n):
        xi = x[i]
        yi = y[i]
        pi = y_hat[i]
        if xi.size(0) == 1:  # 1ch -> 3ch for grid
            xi = xi.repeat(3, 1, 1)
        row = torch.cat([xi, yi, pi], dim=-2)  # vertical concat (H stacked): (C, 3*H, W)
        rows.append(row)
    grid = vutils.make_grid(torch.stack(rows, dim=0), nrow=4, padding=2)
    vutils.save_image(grid, outdir / f"epoch_{epoch:03d}.png")


def depth_to_turbo_tensor(x: torch.Tensor) -> torch.Tensor:
    """Convert depth batch [B,1,H,W]∈[0,1] to RGB [B,3,H,W] with Turbo colormap for visualization."""
    x = x.detach().cpu().clamp(0, 1)
    B, C, H, W = x.shape
    if C == 3:
        return x  # already RGB
    rgb_list = []
    for i in range(B):
        g = (x[i, 0].numpy() * 255.0).round().astype(np.uint8)
        bgr = cv2.applyColorMap(g, cv2.COLORMAP_TURBO)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb_list.append(torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0)
    return torch.stack(rgb_list, dim=0)


def save_batch_panels(epoch: int, split: str, batch_idx: int, x: torch.Tensor, y: torch.Tensor, y_hat: torch.Tensor, outdir: Path):
    """Save a side-by-side panel: [Depth(vis) | GT | Pred]. Always moves tensors to CPU for saving."""
    vis_dir = outdir / "panels" / split / f"epoch_{epoch:03d}"
    ensure_dir(vis_dir)

    # Move tensors to CPU first (avoid device mismatch on cat/grid)
    x_cpu = x.detach().cpu().clamp(0, 1)
    y_cpu = y.detach().cpu().clamp(0, 1)
    yhat_cpu = y_hat.detach().cpu().clamp(0, 1)

    # Depth visualization (Turbo if 1ch)
    x_vis = depth_to_turbo_tensor(x_cpu)

    # Compose horizontal triplets for the whole batch
    panels = torch.cat([x_vis, y_cpu, yhat_cpu], dim=-1)  # (B, C, H, 3W)
    grid = vutils.make_grid(panels, nrow=4, padding=2)
    vutils.save_image(grid, vis_dir / f"batch_{batch_idx:05d}.png")
    # Depth visualization (Turbo if 1ch)
    x_vis = depth_to_turbo_tensor(x)
    # clamp
    y = y.detach().cpu().clamp(0, 1)
    y_hat = y_hat.detach().cpu().clamp(0, 1)
    # Compose horizontal triplets for the whole batch
    panels = torch.cat([x_vis, y, y_hat], dim=-1)  # (B, C, H, 3W)
    grid = vutils.make_grid(panels, nrow=4, padding=2)
    vutils.save_image(grid, vis_dir / f"batch_{batch_idx:05d}.png")


def dump_predictions(model: nn.Module, loader: DataLoader, device: torch.device, outdir: Path, split: str, epoch: int | str = "final", limit: int = -1):
    """Run inference on a loader and save predictions and side-by-side panels.
    - Predictions saved under: outdir/preds/{split}/epoch_xxx/
    - Panels saved under:      outdir/panels/{split}/epoch_xxx/
    """
    model.eval()
    pred_dir = outdir / "preds" / split / f"epoch_{epoch}" if isinstance(epoch, int) else outdir / "preds" / split / str(epoch)
    ensure_dir(pred_dir)

    saved = 0
    with torch.no_grad():
        for b, batch in enumerate(loader):
            x, y, meta = batch
            x = x.to(device)
            # forward
            y_hat = model(x).clamp(0, 1)
            # Save a panel for this batch
            save_batch_panels(epoch if isinstance(epoch, int) else 0, split, b, x, y, y_hat, outdir)

            # Unpack meta (handle dict-of-lists or list-of-dicts)
            if isinstance(meta, dict):
                B = x.size(0)
                metas = [ {k: (meta[k][i] if isinstance(meta[k], (list, tuple)) else meta[k]) for k in meta} for i in range(B) ]
            else:
                metas = meta

            # Save predicted RGB images individually (PNG)
            y_hat_cpu = y_hat.detach().cpu()
            for i in range(y_hat_cpu.size(0)):
                m = metas[i] if isinstance(metas, list) else {}
                side = m.get("side", "?")
                frame = m.get("frame_idx", i)
                fname = f"{saved:06d}_side-{side}_frame-{frame}.png"
                vutils.save_image(y_hat_cpu[i], pred_dir / fname)
                saved += 1
                if 0 < limit <= saved:
                    return
    n = min(x.size(0), limit)
    # make pretty triplets stacked vertically per item
    rows = []
    for i in range(n):
        xi = x[i]
        yi = y[i]
        pi = y_hat[i]
        if xi.size(0) == 1:  # 1ch -> 3ch for grid
            xi = xi.repeat(3, 1, 1)
        # make sure everything is on CPU for grid ops
        xi = xi.detach().cpu().clamp(0, 1)
        yi = yi.detach().cpu().clamp(0, 1)
        pi = pi.detach().cpu().clamp(0, 1)
        row = torch.cat([xi, yi, pi], dim=-2)  # vertical concat (H stacked): (C, 3*H, W)
        rows.append(row)
    grid = vutils.make_grid(torch.stack(rows, dim=0), nrow=4, padding=2)
    vutils.save_image(grid, outdir / f"epoch_{epoch:03d}.png")


def run_epoch(model, loader, optimizer, device, scaler=None, train=True, max_steps=-1, augment: PairedHFlip | None = None):
    if train:
        model.train()
    else:
        model.eval()

    total_l1 = 0.0
    total_psnr = 0.0
    steps = 0

    # Enable AMP only if a scaler is provided *and* enabled
    amp_enabled = (scaler is not None and getattr(scaler, "is_enabled", lambda: False)())

    for batch in loader:
        x, y, _meta = batch  # x: [B,C,H,W] (depth), y: [B,3,H,W] (digit)
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        if augment is not None and train:
            x, y = augment(x, y)

        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp_enabled):
            y_hat = model(x)
            l1 = F.l1_loss(y_hat, y)

        if train:
            optimizer.zero_grad(set_to_none=True)
            if amp_enabled:
                # Correct AMP usage: scale -> backward -> step -> update
                scaler.scale(l1).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                l1.backward()
                optimizer.step()

        with torch.no_grad():
            batch_psnr = psnr(y_hat.detach(), y)

        total_l1 += float(l1.detach().item())
        total_psnr += float(batch_psnr.detach().item())
        steps += 1

        if (max_steps > 0) and (steps >= max_steps):
            break

    return total_l1 / steps, total_psnr / steps


# ---------- Main ----------

def main():
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    outdir = Path(args.outdir)
    ensure_dir(outdir)

    # Save config
    with open(outdir / "hparams.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    # Build dataset (same preprocessing as your viewer)
    ds_full = DepthToTouchDataset(
        base=args.base,
        contact_max_m=args.contact_max_m,
        far_clip_m=args.far_clip_m,
        side=args.side,
        require_both_contact=args.require_both_contact,
        rotate_180=True,
        use_colormap=args.use_colormap,
        resize_to=tuple(args.img_size),
    )

    # Deterministic split
    N = len(ds_full)
    idx = list(range(N))
    random.Random(args.seed).shuffle(idx)
    n_test = int(N * args.test_split)
    n_val = int(N * args.val_split)
    n_train = N - n_val - n_test
    train_idx = idx[:n_train]
    val_idx = idx[n_train:n_train + n_val]
    test_idx = idx[n_train + n_val:]

    ds_train = Subset(ds_full, train_idx)
    ds_val = Subset(ds_full, val_idx)
    ds_test = Subset(ds_full, test_idx)

    in_ch = 3 if args.use_colormap else 1

    # DataLoaders
    train_loader = DataLoader(ds_train, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(ds_val, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    test_loader = DataLoader(ds_test, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    # Model/Optim
    model = UNetSmall(in_ch=in_ch, out_ch=3, base=64, bilinear=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)

    best_val = float("inf")

    # Optional simple paired augmentation
    augment = PairedHFlip(p=0.5)

    for epoch in range(1, args.epochs + 1):
        train_l1, train_psnr = run_epoch(model, train_loader, opt, device, scaler=scaler, train=True, max_steps=args.max_train_steps, augment=augment)
        with torch.no_grad():
            val_l1, val_psnr = run_epoch(model, val_loader, opt, device, scaler=None, train=False)

        print(f"Epoch {epoch:03d} | train L1={train_l1:.4f} PSNR={train_psnr:.2f} | val L1={val_l1:.4f} PSNR={val_psnr:.2f}")

        # Save best
        if val_l1 < best_val:
            best_val = val_l1
            ensure_dir(outdir / "checkpoints")
            torch.save({
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "best_val": best_val,
                "in_ch": in_ch,
                "img_size": args.img_size,
            }, outdir / "checkpoints/best.pt")

        # Save sample predictions + panels and limited per-epoch dumps
        if (epoch % args.save_every) == 0:
            model.eval()
            # one quick grid from first val batch
            for batch in val_loader:
                x, y, _ = batch
                x = x.to(device)
                with torch.no_grad():
                    y_hat = model(x)
                save_sample_grid(epoch, x.cpu(), y, y_hat.cpu(), outdir, limit=args.vis_val_limit)
                break
            # dump a limited number of validation predictions and panels
            dump_predictions(model, val_loader, device, outdir, split="val", epoch=epoch, limit=args.vis_val_limit)

    # Final test eval using best checkpoint
    ckpt = torch.load(outdir / "checkpoints/best.pt", map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    test_l1, test_psnr = run_epoch(model, test_loader, opt, device, scaler=None, train=False)
    print(f"TEST | L1={test_l1:.4f} PSNR={test_psnr:.2f}")

    # Save a final test preview grid (first batch)
    for batch in test_loader:
        x, y, _ = batch
        x = x.to(device)
        with torch.no_grad():
            y_hat = model(x)
        save_sample_grid(epoch=999, x=x.cpu(), y=y, y_hat=y_hat.cpu(), outdir=outdir, limit=args.vis_val_limit)
        break

    # Dump and save ALL test predictions (+ panels). Limit via --save-test-limit
    dump_predictions(model, test_loader, device, outdir, split="test", epoch="final", limit=args.save_test_limit)

    # Export a tiny ONNX (optional)
    try:
        dummy = torch.randn(1, in_ch, args.img_size[1], args.img_size[0], device=device)
        torch.onnx.export(model, dummy, outdir / "depth2touch.onnx", input_names=["depth"], output_names=["digit_rgb"], opset_version=17)
        print("Exported ONNX to:", outdir / "depth2touch.onnx")
    except Exception as e:
        print("ONNX export skipped:", e)

    # Export a tiny ONNX (optional)
    try:
        dummy = torch.randn(1, in_ch, args.img_size[1], args.img_size[0], device=device)
        torch.onnx.export(model, dummy, outdir / "depth2touch.onnx", input_names=["depth"], output_names=["digit_rgb"], opset_version=17)
        print("Exported ONNX to:", outdir / "depth2touch.onnx")
    except Exception as e:
        print("ONNX export skipped:", e)


if __name__ == "__main__":
    main()
