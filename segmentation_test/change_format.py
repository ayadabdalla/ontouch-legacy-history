import os
import numpy as np
import zipfile
import zlib
from scipy.spatial.transform import Rotation as R

# --------------------------------------------------
# INPUT (can be directory OR .npy file)
# --------------------------------------------------
INPUT_PATH = "/home/opid30up/ontouch/data/soft_objects/Strawberry_1/extracted_recording_1763481945/sam3D_output_orbbec/sam3D_all_frames.npy"
NEW_OUT_PATH = os.path.join(
    os.path.dirname(INPUT_PATH),
    "sam3D_all_frames.npy"
)

cam = "orbbec"

bad_zip = []
corrupted_content = []

# ==================================================
# CASE 1: INPUT IS .NPY FILE
# ==================================================
if os.path.isfile(INPUT_PATH) and INPUT_PATH.endswith(".npy"):
    print("[INFO] Input is a .npy file")

    data = np.load(INPUT_PATH, allow_pickle=True)
    # breakpoint()
   
    print("[INFO] Converting OLD .npy format → NEW format")

    old_dict = data.item()
    frame_indices = [int(k) for k in old_dict if str(k).isdigit()]
    max_frame = max(frame_indices)

    all_frames = [{cam: None} for _ in range(max_frame + 1)]

    for k, frame_dict in old_dict.items():
        if str(k).isdigit():
            all_frames[int(k)][cam] = frame_dict

    np.save(NEW_OUT_PATH, all_frames)
    print(f"[DONE] Saved converted file to {NEW_OUT_PATH}")

# ==================================================
# CASE 2: INPUT IS DIRECTORY OF .NPZ FILES
# ==================================================
elif os.path.isdir(INPUT_PATH):
    print("[INFO] Input is a directory of .npz files")

    npz_files = sorted(
        f for f in os.listdir(INPUT_PATH)
        if f.endswith(".npz")
    )

    if not npz_files:
        raise RuntimeError("No .npz files found in directory")

    # ---- First pass: determine max frame index ----
    frame_indices = []
    for fname in npz_files:
        try:
            frame_indices.append(int(os.path.splitext(fname)[0]))
        except ValueError:
            continue

    if not frame_indices:
        raise RuntimeError("No valid frame indices found in NPZ filenames.")

    max_frame = max(frame_indices)

    all_frames = [{cam: None} for _ in range(max_frame + 1)]

    # ---- Second pass: load and populate ----
    for fname in npz_files:
        frame_id_str = os.path.splitext(fname)[0]
        npz_path = os.path.join(INPUT_PATH, fname)

        try:
            frame_idx = int(frame_id_str)
            data = np.load(npz_path, allow_pickle=True)

            frame_dict = {}
            for k in data.files:
                frame_dict[k] = data[k]

            # build pose_matrix if possible
            if "translation" in frame_dict and "rotation" in frame_dict:
                try:
                    t = np.asarray(frame_dict["translation"]).reshape(-1)[:3]
                    q = np.asarray(frame_dict["rotation"]).reshape(-1)[:4]
                    T = np.eye(4, dtype=np.float32)
                    T[:3, :3] = R.from_quat(q).as_matrix()
                    T[:3, 3] = t
                    frame_dict["pose_matrix"] = T
                except Exception:
                    frame_dict["pose_matrix"] = None
            else:
                frame_dict["pose_matrix"] = None

            all_frames[frame_idx][cam] = frame_dict
            print(f"[OK] frame {frame_idx}")

        except zipfile.BadZipFile:
            bad_zip.append(frame_id_str)
        except (zlib.error, OSError, ValueError, RuntimeError):
            corrupted_content.append(frame_id_str)

    np.save(NEW_OUT_PATH, all_frames)

    print("\n========== SUMMARY ==========")
    print(f"Total frames (dense)  : {len(all_frames)}")
    print(f"Valid frames          : {sum(all_frames[i][cam] is not None for i in range(len(all_frames)))}")
    print(f"Bad ZIP files         : {len(bad_zip)}")
    print(f"Corrupted content     : {len(corrupted_content)}")
    print(f"\nSaved merged file to:\n{NEW_OUT_PATH}")

# ==================================================
# INVALID INPUT
# ==================================================
else:
    raise RuntimeError(f"Unsupported input path: {INPUT_PATH}")
