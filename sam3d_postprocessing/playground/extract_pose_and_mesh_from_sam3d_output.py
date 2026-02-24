"""
Extract pose and mesh from a SAM3D per-frame .npy output file.

Input:
    A .npy file saved with allow_pickle=True containing a dict keyed by camera name (e.g. "rs_D405").
    Each camera entry is a dict with:
        - "translation" : torch.Tensor or np.ndarray  (3,)
        - "rotation"    : torch.Tensor or np.ndarray  (3, 3) or (4,) quaternion
        - "scale"       : torch.Tensor or np.ndarray  scalar or (3,)
        - "mesh"        : list of mesh objects, each with:
            - .vertices      : torch.Tensor  (V, 3)
            - .faces         : torch.Tensor  (F, 3)
            - .vertex_attrs  : torch.Tensor  (V, C)  optional vertex colors

Output (written to cfg.out_dir):
    pose.npz  — compressed numpy archive with keys: translation, rotation, scale
    mesh.obj  — trimesh-exported mesh with vertex colors if available

Config (extract_pose_and_mesh_from_sam3d_output.yaml):
    frame_npy_path : path to the per-frame .npy file
    out_dir        : directory where outputs are saved
    camera_key     : key used to select the camera entry from the frame dict
"""

import os
import numpy as np
import torch
import trimesh
from omegaconf import OmegaConf
from notebook.inference import Inference  # noqa: F401  (kept for upstream compatibility)


cfg = OmegaConf.load(
    os.path.join(os.path.dirname(__file__), "extract_pose_and_mesh_from_sam3d_output.yaml")
)

os.makedirs(cfg.out_dir, exist_ok=True)

data = np.load(cfg.frame_npy_path, allow_pickle=True)
frame_entry = data.item()

sam3d_out = frame_entry[cfg.camera_key]
print("Keys in SAM3D output:", sam3d_out.keys())

# --- pose ---
pose_dict = {}
for k in ["translation", "rotation", "scale"]:
    if k in sam3d_out:
        v = sam3d_out[k]
        if torch.is_tensor(v):
            v = v.detach().cpu().numpy()
        pose_dict[k] = v

if pose_dict:
    np.savez_compressed(os.path.join(cfg.out_dir, "pose.npz"), **pose_dict)
    print("[SAVED] pose.npz")

# --- mesh ---
mesh_data = sam3d_out["mesh"][0]
vertices = mesh_data.vertices.detach().cpu().numpy()
faces    = mesh_data.faces.detach().cpu().numpy()
colors = (
    mesh_data.vertex_attrs.detach().cpu().numpy()
    if hasattr(mesh_data, "vertex_attrs") and mesh_data.vertex_attrs is not None
    else None
)

trimesh.Trimesh(vertices=vertices, faces=faces, vertex_colors=colors, process=False).export(
    os.path.join(cfg.out_dir, "mesh.obj")
)
print("[SAVED] mesh.obj")

print(f"\nAll SAM3D outputs saved in:\n{cfg.out_dir}")
