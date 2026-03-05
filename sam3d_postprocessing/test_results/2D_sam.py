import sys
import cv2
import numpy as np
import time
import os
from typing import List, Tuple
from omegaconf import OmegaConf

# ---------------- PATHS ----------------
sys.path.append("/home/opid30up/ontouch")
sys.path.append("/home/opid30up/sam-3d-objects")

from camera.orbbec_camera import OrbbecCamera
from camera.realsense_camera import RealSenseCamera
from sam.src.sam2_class import SAM2Segmentator

# ---------------- CONFIG ----------------
cfg = OmegaConf.load(
    "/home/opid30up/ontouch/collection/config/interactive_controller_cfg.yaml"
)

WINDOW = "SAM2_CAMERA"
MASK_DIR = "/home/opid30up/ontouch/sam3d_postprocessing/test_results/kiwi/masks"
IMG_DIR = "/home/opid30up/ontouch/sam3d_postprocessing/test_results/kiwi/images"
Depth_DIR = "/home/opid30up/ontouch/sam3d_postprocessing/test_results/kiwi/depth"

os.makedirs(MASK_DIR, exist_ok=True)
os.makedirs(IMG_DIR, exist_ok=True)
os.makedirs(Depth_DIR, exist_ok=True)

# ---------------- CAMERA SELECTION ----------------
print("\nSelect camera:")
print("1 - Orbbec")
print("2 - RealSense")

camera_choice = input("Enter choice (1/2): ").strip()

camera_type = None
camera = None

# ---------------- REALSENSE CONFIG ----------------
realsense_devices = {
    "D435": "244222071045",
    "D405": "218622278131",
}

realsense_cfg = OmegaConf.create({
    "width": 640,
    "height": 480,
    "fps": 30,
})

if camera_choice == "1":
    camera_type = "orbbec"
    camera = OrbbecCamera()
    camera.initialize_stream(enable_sync=True)
    print("[Orbbec] Camera initialized")

elif camera_choice == "2":
    camera_type = "realsense"

    print("\nAvailable RealSense cameras:")
    for i, (name, serial) in enumerate(realsense_devices.items()):
        print(f"{i} - {name} ({serial})")

    idx = int(input("Select RealSense camera index: "))
    cam_name = list(realsense_devices.keys())[idx]
    serial = realsense_devices[cam_name]

    camera = RealSenseCamera()
    camera.initialize_stream(serial_number=serial, cfg=realsense_cfg)

    print(f"[RealSense] {cam_name} initialized")

else:
    raise ValueError("Invalid camera selection")

# ---------------- SAM2 ----------------
sam2 = SAM2Segmentator(
    model_cfg=cfg.sam2_cfg.model_cfg,
    checkpoint_path=cfg.sam2_cfg.checkpoint,
)
print("[SAM2] Segmentator initialized")

prompt_points: List[Tuple[int, int]] = []
streaming_active = False
current_rgb = None
current_mask = None

# ---------------- MOUSE CALLBACK ----------------
def mouse_callback(event, x, y, flags, param):
    global prompt_points, streaming_active, current_rgb

    if event == cv2.EVENT_LBUTTONDOWN and current_rgb is not None:
        print(f"[SAM2] Click at ({x}, {y})")

        prompt_points = [(x, y)]

        sam2.start_streaming_prompt(
            frame=current_rgb,
            points=prompt_points,
            labels=[1],
            obj_id=1,
        )

        streaming_active = True
        print("[SAM2] Streaming started")

# ---------------- UI ----------------
cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
cv2.setMouseCallback(WINDOW, mouse_callback)

print("Click to segment. Press 's' to save image+mask+depth. Press 'q' to quit.")

# ---------------- MAIN LOOP ----------------
# ---------------- FIND NEXT SAVE INDEX ----------------
def get_next_index(directory, prefix):
    existing = [
        int(f.replace(prefix, "").split(".")[0])
        for f in os.listdir(directory)
        if f.startswith(prefix)
    ]
    return max(existing) + 1 if existing else 0

save_idx = get_next_index(IMG_DIR, "image_")
print(f"[INFO] Starting save index at {save_idx}")


while True:
    # -------- CAMERA FETCH --------
    if camera_type == "orbbec":
        color_bgr, depth, depth_scale = camera.get_aligned_rgbd()

    elif camera_type == "realsense":
        color_bgr, depth, depth_scale = camera.get_aligned_rgbd()

    if color_bgr is None:
        continue

    rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)
    current_rgb = rgb
    display = color_bgr.copy()

    # -------- SAM2 STREAMING --------
    if streaming_active:
        overlay, _ = sam2.update_stream_frame(current_rgb, obj_id=1)
        current_mask = sam2.get_best_mask()

        if overlay is not None:
            display = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)

    cv2.imshow(WINDOW, display)

    key = cv2.waitKey(1) & 0xFF

    # -------- SAVE --------
    if key == ord("s"):
        if current_mask is None or current_rgb is None:
            print("[WARN] No mask to save yet")
            continue

        mask_path  = os.path.join(MASK_DIR, f"mask_{save_idx}.png")
        img_path   = os.path.join(IMG_DIR,  f"image_{save_idx}.png")
        depth_path = os.path.join(Depth_DIR,  f"depth_{save_idx}.npy")

        cv2.imwrite(mask_path, (current_mask.astype(np.uint8) * 255))
        cv2.imwrite(img_path, rgb)
        np.save(depth_path, depth)

        print(f"[SAVE] Image saved to {img_path}")
        print(f"[SAVE] Mask  saved to {mask_path}")
        print(f"[SAVE] Depth saved to {depth_path}")

        save_idx += 1

    # -------- EXIT --------
    if key == ord("q"):
        break

# ---------------- CLEANUP ----------------
camera.stop_stream()
cv2.destroyAllWindows()
print("Stopped.")
