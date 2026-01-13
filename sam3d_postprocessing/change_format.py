import os
import numpy as np
import zipfile
import zlib

OLD_OUT_DIR = "/home/opid30up/ontouch/data/soft_objects/Strawberry_0/extracted_recording_1763481457/sam3D_output_orbbec"
NEW_OUT_PATH = os.path.join(
    OLD_OUT_DIR,
    "sam3D_all_frames.npy"
)

all_frames = {}
bad_zip = []
corrupted_content = []

npz_files = sorted(
    f for f in os.listdir(OLD_OUT_DIR)
    if f.endswith(".npz")
)

for fname in npz_files:
    frame_id = os.path.splitext(fname)[0]
    npz_path = os.path.join(OLD_OUT_DIR, fname)

    try:
        # ---- stage 1: zip validity ----
        data = np.load(npz_path, allow_pickle=True)

        frame_dict = {}

        # ---- stage 2: per-array safety ----
        for k in data.files:
            try:
                frame_dict[k] = data[k]
            except Exception as e:
                raise RuntimeError(f"Array '{k}' corrupted") from e

        all_frames[frame_id] = frame_dict
        print(f"[OK] {frame_id}")

    except zipfile.BadZipFile as e:
        print(f"[BAD ZIP] {frame_id} → {e}")
        bad_zip.append(frame_id)
        continue

    except (zlib.error, OSError, ValueError, RuntimeError) as e:
        print(f"[CORRUPTED DATA] {frame_id} → {e}")
        corrupted_content.append(frame_id)
        continue

# ---- save only valid frames ----
np.save(NEW_OUT_PATH, all_frames)

print("\n========== SUMMARY ==========")
print(f"Valid frames          : {len(all_frames)}")
print(f"Bad ZIP files         : {len(bad_zip)}")
print(f"Corrupted content     : {len(corrupted_content)}")

if bad_zip:
    print("\nBad ZIP frame IDs:")
    for f in bad_zip:
        print("  -", f)

if corrupted_content:
    print("\nCorrupted-content frame IDs:")
    for f in corrupted_content:
        print("  -", f)

print(f"\nSaved merged file to:\n{NEW_OUT_PATH}")
