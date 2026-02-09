"""
Merge per-frame SAM3D outputs into a single dense .npy file.

Supports two input modes:
  1. Directory of per-frame .npy files (e.g. frame_0.npy, frame_42.npy, ...)
     -> Merges them into a dense list indexed by frame number.
        Missing frames are filled with {cam: None}.

  2. Already-aggregated .npy file
     -> Sanitizes / re-validates the file. Useful when the .npy was produced
        by a different script or pipeline version that may not conform to
        the expected {cam: data} dict format.

Output format:
  A list of length (max_frame_index + 1), where each element is either:
    - {"orbbec": <frame_data_dict>}   (valid frame)
    - {"orbbec": None}                (missing or invalid frame)

  Load with: np.load("sam3D_all_frames.npy", allow_pickle=True)
"""

import os
import numpy as np

# --------------------------------------------------
# INPUT (directory OR aggregated .npy)
# --------------------------------------------------
INPUT_PATH = "/mnt/air_lab_drive/ayad/sam3D_strawberry_recordings/Strawberry_4/extracted_recording_1769772804/sam3D_output_orbbec/per_frame"

NEW_OUT_PATH = os.path.join(
    os.path.dirname(INPUT_PATH),
    "sam3D_all_frames.npy"
)

cam = "orbbec"

# ==========================================================
# Mode 1: Sanitize an already-aggregated .npy file
# ----------------------------------------------------------
# Defensive pass for .npy files produced externally.
# Checks that every entry is a dict with `cam` as a key;
# replaces non-conforming entries with {cam: None}.
# Note: if the file was created by Mode 2 below, all entries
# already satisfy this format, so this is effectively a no-op.
# ==========================================================
if os.path.isfile(INPUT_PATH) and INPUT_PATH.endswith(".npy"):
    print("[INFO] Input is aggregated sam3D_all_frames.npy")

    data = np.load(INPUT_PATH, allow_pickle=True)

    all_frames = []
    for i, entry in enumerate(data):
        # `cam in entry` checks dict keys — True if "orbbec" is a key
        if isinstance(entry, dict) and cam in entry:
            all_frames.append(entry)
        else:
            all_frames.append({cam: None})

    np.save(NEW_OUT_PATH, all_frames)
    print(f"[DONE] Saved validated file to {NEW_OUT_PATH}")


# ==========================================================
# Mode 2: Merge a directory of per-frame .npy files
# ----------------------------------------------------------
# Each file is expected to be a pickled dict: {"orbbec": ...}.
# Builds a dense list so that list index == frame number.
# Gaps (missing frame files) are filled with {cam: None}.
# ==========================================================
elif os.path.isdir(INPUT_PATH):
    print("[INFO] Input is directory of per-frame .npy files")

    frame_files = sorted(
        f for f in os.listdir(INPUT_PATH)
        if f.endswith(".npy")
    )

    if not frame_files:
        raise RuntimeError("No per-frame .npy files found")

    # ---- Determine max frame index ----
    frame_indices = []
    for f in frame_files:
        try:
            idx = int(f.replace("frame_", "").replace(".npy", ""))
            frame_indices.append(idx)
        except ValueError:
            continue

    if not frame_indices:
        raise RuntimeError("No valid frame indices found")

    max_frame = max(frame_indices)

    # ---- Dense list with None defaults ----
    all_frames = [{cam: None} for _ in range(max_frame + 1)]

    # ---- Load per-frame outputs ----
    for f in frame_files:
        frame_path = os.path.join(INPUT_PATH, f)

        try:
            idx = int(f.replace("frame_", "").replace(".npy", ""))
            frame_entry = np.load(frame_path, allow_pickle=True).item()

            if isinstance(frame_entry, dict) and cam in frame_entry:
                all_frames[idx] = frame_entry
                print(f"[OK] frame {idx}")
            else:
                print(f"[WARN] frame {idx} invalid format")

        except Exception as e:
            print(f"[ERR] frame {f}: {e}")

    np.save(NEW_OUT_PATH, all_frames)

    print("\n========== SUMMARY ==========")
    print(f"Total frames (dense): {len(all_frames)}")
    print(
        f"Valid frames       : "
        f"{sum(all_frames[i][cam] is not None for i in range(len(all_frames)))}"
    )
    print(f"\nSaved merged file to:\n{NEW_OUT_PATH}")


else:
    raise RuntimeError(f"Unsupported input path: {INPUT_PATH}")
