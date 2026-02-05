import sys
import cv2
import numpy as np
import time
import os
from typing import List, Tuple
from omegaconf import OmegaConf

# Paths
sys.path.append("/home/opid30up/ontouch")
sys.path.append("/home/opid30up/sam-3d-objects")

from camera.orbbec_camera import OrbbecCamera
from sam.src.sam2_class import SAM2Segmentator

# ---------------- CONFIG ----------------
cfg = OmegaConf.load(
    "/home/opid30up/ontouch/collection/config/interactive_controller_cfg.yaml"
)

WINDOW = "ORBBEC_SAM2"
MASK_DIR = "masks"
IMG_DIR = "images"

os.makedirs(MASK_DIR, exist_ok=True)
os.makedirs(IMG_DIR, exist_ok=True)

IMAGE_FILE = os.path.join(IMG_DIR, "image.png")
MASK_FILE  = os.path.join(MASK_DIR, "mask.png")

# ---------------- ORBBEC ----------------
orbbec = OrbbecCamera()
orbbec.initialize_stream(enable_sync=True)
print("[Orbbec] Camera initialized")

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

print("Click to segment. Press 's' to save image+mask. Press 'q' to quit.")

# ---------------- MAIN LOOP ----------------
     
save_idx = 0
while True:
    color_bgr, depth, depth_scale = orbbec.get_aligned_rgbd()
    if color_bgr is None:
        continue

    rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)
    current_rgb = rgb
    display = color_bgr.copy()

    if streaming_active:
        overlay, _ = sam2.update_stream_frame(current_rgb, obj_id=1)
        current_mask = sam2.get_best_mask()

        if overlay is not None:
            display = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)

    cv2.imshow(WINDOW, display)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("s"):
        if current_mask is None or current_rgb is None:
            print("[WARN] No mask to save yet")
            continue

        mask_path = os.path.join(MASK_DIR, f"mask_{save_idx}.png")
        img_path  = os.path.join(IMG_DIR,  f"image_{save_idx}.png")

        cv2.imwrite(mask_path, (current_mask.astype(np.uint8) * 255))
        cv2.imwrite(img_path, cv2.cvtColor(current_rgb, cv2.COLOR_RGB2BGR))

        print(f"[SAVE] Image saved to {img_path}")
        print(f"[SAVE] Mask  saved to {mask_path}")

        save_idx += 1


    if key == ord("q"):
        break

# ---------------- CLEANUP ----------------
orbbec.stop_stream()
cv2.destroyAllWindows()
print("Stopped.")
