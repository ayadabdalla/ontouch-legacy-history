import numpy as np
import trimesh
import json
import os
import torch

# -------------------------------------------------
# CONFIG
# -------------------------------------------------
FRAME_NPY_PATH = "/home/opid30up/ontouch/data/soft_strawberries/Strawberry_0/extracted_recording_1760631203/mesh_only/sam3D_output_orbbec/per_frame/frame_000029.npy"

OUT_DIR = "/home/opid30up/ontouch/data/soft_objects/Strawberry_0/extracted_recording_1763481457/Mesh_files/frame_000214"
os.makedirs(OUT_DIR, exist_ok=True)


data = np.load(FRAME_NPY_PATH, allow_pickle=True)
frame_entry = data.item()

# camera-specific entry
sam3d_out = frame_entry["orbbec"]

print("Keys in SAM3D output:", sam3d_out.keys())



pose_dict = {}

for k in ["translation", "rotation", "scale"]:
    if k in sam3d_out:
        v = sam3d_out[k]
        if torch.is_tensor(v):
            v = v.detach().cpu().numpy()
        pose_dict[k] = v

if pose_dict:
    np.savez_compressed(
        os.path.join(OUT_DIR, "pose.npz"),
        **pose_dict
    )
    print("[SAVED] pose.npz")


mesh_data = sam3d_out["mesh"][0]

vertices = mesh_data.vertices.detach().cpu().numpy()
faces    = mesh_data.faces.detach().cpu().numpy()

colors = (
    mesh_data.vertex_attrs.detach().cpu().numpy()
    if hasattr(mesh_data, "vertex_attrs") and mesh_data.vertex_attrs is not None
    else None
)

mesh = trimesh.Trimesh(
    vertices=vertices,
    faces=faces,
    vertex_colors=colors,
    process=False,
)

mesh.export(os.path.join(OUT_DIR, "mesh.obj"))
print("[SAVED] mesh.obj")

print(f"\nAll SAM3D outputs saved in:\n{OUT_DIR}")
