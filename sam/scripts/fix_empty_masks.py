"""
Scan already-processed SAM2 outputs for empty masks and offer interactive
re-segmentation for any recording/camera pair that has gaps.

Workflow
--------
1. Traverse the same directory layout as run_sam2_offline.py, but only visit
   recordings that have already been processed (mask PNG directory exists).
2. For each (recording, camera) pair, load the mask PNGs and identify frames
   whose mask area is at or below ``loss_threshold`` pixels.
3. If empty masks are found, display the first empty frame in a CV2 window and
   print a summary to the terminal.
4. The user presses:
     Y  — re-segment this recording interactively (SAM2 runs with on_loss=interactive)
     N  — skip and move to the next recording
     Q  — quit the review session entirely
5. On confirmation, SAM2 re-segments the full recording and overwrites the
   existing PNG masks and the segmentation_masks.npy entry for that camera.

Config
------
Shares the same config file as run_sam2_offline.py
(sam/config/run_sam2_offline.yaml).  All fields can be overridden on the
command line with key=value syntax:

    python fix_empty_masks.py
    python fix_empty_masks.py loss_threshold=100
    python fix_empty_masks.py objects=[grapes,apples]
"""

import sys
from pathlib import Path

from omegaconf import OmegaConf

import cv2
import numpy as np

# Reuse helpers from the sibling script.
_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE))
from run_sam2_offline import (
    SAM2OfflinePredictor,
    load_frame_paths,
    read_frame_at,
    save_masks,
    save_masks_npy,
    save_overlays,
    run_single,
)


# ──────────────────────────────────────────────────────────────────────────────
# Discovery: find processed recordings that may have empty masks
# ──────────────────────────────────────────────────────────────────────────────

def discover_processed_recordings(cfg) -> list[dict]:
    """
    Mirror of discover_recordings() from run_sam2_offline, but returns only
    recordings that have already been processed (mask PNG directory exists).
    """
    input_base = Path(cfg.input_base)
    output_subdir: str = OmegaConf.select(
        cfg, "output_subdir", default="segmentation_masks/sam2_output"
    )
    cameras = cfg.cameras

    if OmegaConf.select(cfg, "objects") is None:
        obj_dirs = sorted(p for p in input_base.iterdir() if p.is_dir())
    else:
        obj_dirs = [input_base / obj_type for obj_type in cfg.objects]

    runs: list[dict] = []
    for obj_dir in obj_dirs:
        if not obj_dir.is_dir():
            continue
        obj_type = obj_dir.name

        instance_dirs = sorted(
            p for p in obj_dir.iterdir()
            if p.is_dir() and p.name.startswith(f"{obj_type}_")
        )
        for inst_dir in instance_dirs:
            recording_dirs = sorted(
                p for p in inst_dir.iterdir()
                if p.is_dir() and p.name.startswith("extracted_recording_")
            )
            for rec_dir in recording_dirs:
                for cam in cameras:
                    input_path = rec_dir / cam.dir
                    masks_dir = rec_dir / output_subdir / cam.name
                    npy_dir   = rec_dir / Path(output_subdir).parent
                    label = f"{obj_type}/{inst_dir.name}/{rec_dir.name}/{cam.name}"

                    if not input_path.is_dir():
                        continue
                    if not masks_dir.is_dir() or not any(masks_dir.glob("*_mask.png")):
                        continue  # not yet processed

                    runs.append({
                        "input":       str(input_path),
                        "output":      str(masks_dir),
                        "npy_dir":     str(npy_dir),
                        "camera_name": cam.name,
                        "prompt_frame": int(OmegaConf.select(cfg, "prompt_frame", default=0)),
                        "point":       OmegaConf.select(cfg, "point", default=None),
                        "label":       label,
                    })

    return runs


# ──────────────────────────────────────────────────────────────────────────────
# Empty-mask detection in an existing output directory
# ──────────────────────────────────────────────────────────────────────────────

def find_empty_mask_indices(masks_dir: str, loss_threshold: int) -> list[int]:
    """
    Load all *_mask.png files in masks_dir (sorted by name) and return the
    0-based indices of those whose pixel area is at or below loss_threshold.
    """
    mask_paths = sorted(Path(masks_dir).glob("*_mask.png"))
    empty: list[int] = []
    for idx, mp in enumerate(mask_paths):
        img = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
        if img is None or int(img.sum() // 255) <= loss_threshold:
            empty.append(idx)
    return empty


# ──────────────────────────────────────────────────────────────────────────────
# Interactive review window
# ──────────────────────────────────────────────────────────────────────────────

def ask_user_resegment(
    run: dict,
    empty_indices: list[int],
) -> str:
    """
    Display the first empty frame and ask whether to re-segment.

    Blocks until the user presses:
      Y  → 'yes'
      N  → 'no'
      Q  → 'quit'

    Returns one of 'yes', 'no', 'quit'.
    """
    first_empty = empty_indices[0]
    try:
        frame_bgr = read_frame_at(run["input"], first_empty)
    except Exception:
        frame_bgr = np.zeros((480, 640, 3), dtype=np.uint8)

    title = (
        f"{run['label']}  |  {len(empty_indices)} empty mask(s), "
        f"first at frame {first_empty}  |  Y=resegment  N=skip  Q=quit"
    )
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    cv2.imshow(title, frame_bgr)

    result = "no"
    while True:
        key = cv2.waitKey(30) & 0xFF
        if key == ord("y"):
            result = "yes"
            break
        elif key == ord("n"):
            result = "no"
            break
        elif key == ord("q"):
            result = "quit"
            break

    cv2.destroyAllWindows()
    return result


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────

def main():
    cfg_path = Path(__file__).parent.parent / "config" / "run_sam2_offline.yaml"
    cfg = OmegaConf.load(cfg_path)
    cfg = OmegaConf.merge(cfg, OmegaConf.from_cli())

    loss_threshold: int  = OmegaConf.select(cfg, "loss_threshold", default=0)
    save_overlays_flag: bool = bool(OmegaConf.select(cfg, "save_overlays", default=True))

    runs = discover_processed_recordings(cfg)
    if not runs:
        print("No processed recordings found — run run_sam2_offline.py first.")
        sys.exit(0)

    print(f"\nScanning {len(runs)} processed recording(s) for empty masks…\n")

    # First pass: identify which recordings have empty masks.
    flagged: list[tuple[dict, list[int]]] = []
    for run in runs:
        empty = find_empty_mask_indices(run["output"], loss_threshold)
        if empty:
            flagged.append((run, empty))
            print(
                f"  [EMPTY] {run['label']} — "
                f"{len(empty)} empty mask(s) at frames {empty[:10]}"
                f"{'…' if len(empty) > 10 else ''}"
            )
        else:
            print(f"  [OK]    {run['label']}")

    if not flagged:
        print("\nAll masks look good — nothing to fix.")
        sys.exit(0)

    print(f"\nFound {len(flagged)} recording(s) with empty masks.")

    # Lazy-load the predictor only when the user actually confirms at least one run.
    predictor: SAM2OfflinePredictor | None = None

    for run, empty_indices in flagged:
        print(f"\n{'='*60}")
        print(f"Recording : {run['label']}")
        print(f"Input     : {run['input']}")
        print(f"Output    : {run['output']}")
        print(f"Empty frames ({len(empty_indices)}): {empty_indices[:20]}"
              f"{'…' if len(empty_indices) > 20 else ''}")
        print(f"{'='*60}")

        decision = ask_user_resegment(run, empty_indices)

        if decision == "quit":
            print("Quitting review session.")
            break
        elif decision == "no":
            print("Skipped.")
            continue

        # User confirmed re-segmentation.
        if predictor is None:
            print("\nLoading SAM2 model…")
            predictor = SAM2OfflinePredictor(
                model_cfg=cfg.config, checkpoint=cfg.checkpoint
            )

        print(f"\nRe-segmenting {run['label']} interactively…")
        run_single(
            predictor,
            run,
            loss_threshold=loss_threshold,
            save_overlays_flag=save_overlays_flag,
            on_loss="interactive",
        )
        print(f"Done — masks updated for {run['label']}.")


if __name__ == "__main__":
    main()
