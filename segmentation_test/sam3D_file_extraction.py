import numpy as np
import trimesh
import json
import os

#change this to loop over each frame by index, right now i have set it to only one frame extraction to debug
FRAME_NPZ_PATH = "/home/opid30up/ontouch/data/soft_objects/Strawberry_0/extracted_recording_1763481457/checkformask/sam3D_output/00062.npz"

BASE_DIR = os.path.dirname(FRAME_NPZ_PATH)
FRAME_ID = os.path.splitext(os.path.basename(FRAME_NPZ_PATH))[0]

#CREATE FRAME FOLDER 
FRAME_DIR = os.path.join(BASE_DIR, FRAME_ID)
os.makedirs(FRAME_DIR, exist_ok=True)

data = np.load(FRAME_NPZ_PATH, allow_pickle=True)
sam3d_out = {k: data[k] for k in data.files}

print("Keys in SAM3D output:", sam3d_out.keys())

np.savez_compressed(
    os.path.join(FRAME_DIR, "pose.npz"),
    translation=sam3d_out["translation"],
    rotation=sam3d_out["rotation"],
    scale=sam3d_out["scale"],
)

# SAVE IOU + FITNESS 
iou_fitness = {
    "iou": float(np.asarray(sam3d_out["iou"])),
    "fitness": float(np.asarray(sam3d_out["fitness"])),
}

with open(os.path.join(FRAME_DIR, "iou_fitness.json"), "w") as f:
    json.dump(iou_fitness, f, indent=2)

SKIP_KEYS = {"mesh", "gs", "iou", "fitness", "translation", "rotation", "scale"}

for k, v in sam3d_out.items():
    if k in SKIP_KEYS:
        continue
    np.save(os.path.join(FRAME_DIR, f"{k}.npy"), v)


mesh_data = sam3d_out["mesh"][0]

vertices = mesh_data.vertices.detach().cpu().numpy()
faces    = mesh_data.faces.detach().cpu().numpy()
colors   = (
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

mesh.export(os.path.join(FRAME_DIR, "mesh.obj"))


gs = sam3d_out["gs"].item()
gs.save_ply(os.path.join(FRAME_DIR, "gs.ply"))

print(f"All SAM3D outputs saved in: {FRAME_DIR}")
