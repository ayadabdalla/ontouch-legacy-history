import sys
import os
from typing import Tuple

from git import List
from omegaconf import OmegaConf

# FIX: Absolute path to sam-3d-objects folder
sys.path.append("/home/opid30up/sam-3d-objects")

# FIX: Absolute path to ontouch root (for camera/)
sys.path.append("/home/opid30up/ontouch")

from addict import Dict
import cv2
import numpy as np
import torch
import trimesh

from notebook.inference import Inference
from sam3d_objects.utils.visualization.image_mesh import mesh_from_pointmap
from camera.orbbec_camera import OrbbecCamera
from sam.src.sam2_class import SAM2Segmentator

cfg: OmegaConf = OmegaConf.load("/home/opid30up/ontouch/collection/config/interactive_controller_cfg.yaml")
sam2_segmentators: Dict[str, SAM2Segmentator] = {}
sam2_prompt_points: Dict[str, List[Tuple[int, int]]] = {}
seg = SAM2Segmentator(
                        model_cfg=cfg.sam2_cfg.model_cfg,
                        checkpoint_path=cfg.sam2_cfg.checkpoint_path,
                    )
cam = "orbbec"
sam2_segmentators[cam] = seg
print(f"SAM2 segmentation initialized for camera: {cam}")

if event == cv2.EVENT_LBUTTONDOWN:
    print(f"Added foreground point at ({x}, {y})")

    # Reset prompt points for this camera on each click
    sam2_prompt_points[cam] = [(x, y)]

    # Recreate the segmentator each time
    seg = SAM2Segmentator(
        model_cfg=self.sam2_model_cfg,
        checkpoint_path=self.sam2_checkpoint,
    )
    self.sam2_segmentators[cam] = seg
    print(f"SAM2 segmentation reinitialized for camera: {cam}")

    # Start fresh segmentation streaming
    self.sam2_segmentators[cam].start_streaming_prompt(
        frame=self.current_color_image,
        points=self.sam2_prompt_points[cam],
        labels=[1],
        obj_id=1,
    )


# 1. Load SAM3D
sam3 = Inference("/home/opid30up/sam-3d-objects/checkpoints/hf-download/checkpoints/pipeline.yaml", compile=False)

# 2. Initialize Orbbec
orbbec = OrbbecCamera()
orbbec.initialize_stream(enable_sync=True)

# 3. Initialize SAM2 for streaming segmentation
sam2_segmentator = SAM2Segmentator(model_cfg="sam2_hiera_large.yaml", checkpoint_path=None)
print("Press 'q' to stop streaming")

while True:

    # Get frame
    try:
        color_bgr, depth_data, depth_scale = orbbec.get_aligned_rgbd()
    except Exception as e:
        print(f"Error getting Orbbec frame: {e}")
        continue

    if color_bgr is None:
        print("No Orbbec frame, skipping...")
        continue

    # Convert to RGB
    rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)
    # mask = sam_output["mask"] if "mask" in sam_output else sam_output["segmentation"]
    # run sam2 to get the mask


    # SAM3D inference
    sam_output = sam3(image=rgb, mask=mask)

    # Extract pointmap + mask
    pointmap = sam_output["pointmap"]




    if torch.is_tensor(pointmap):
        pointmap = pointmap.detach().cpu().numpy()
    if torch.is_tensor(mask):
        mask = mask.detach().cpu().numpy()

    if mask.ndim == 3:
        mask = mask[..., 0]
    mask = mask > 0

    # Create mesh
    mesh_data = mesh_from_pointmap(
        pointmap=pointmap,
        image=rgb,
        mask=mask
    )

    mesh = trimesh.Trimesh(
        vertices=mesh_data.vertices,
        faces=mesh_data.faces,
        vertex_colors=mesh_data.vertex_colors,
        process=False
    )

    # Show mesh (opens viewer window)
    mesh.show()  # or mesh.scene().show()

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


# Stop Orbbec camera
orbbec.stop_stream()
print("Camera stopped.")
