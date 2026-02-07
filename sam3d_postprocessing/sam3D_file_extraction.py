import numpy as np
import trimesh
import json
import os
from notebook.inference import Inference
import torch

#change this to loop over each frame by index, right now i have set it to only one frame extraction to debug
FRAME_NPZ_PATH = "/home/epon04yc/ontouch/collection/interactive_controller_records/Strawberry_2/extracted_recording_1770006113/sam3d_outputs/sam3d_outputs.npz"

BASE_DIR = os.path.dirname(FRAME_NPZ_PATH)
for FRAME_ID in range(924,925):
    #CREATE FRAME FOLDER 
    FRAME_DIR = os.path.join(BASE_DIR, "frame_{:04d}".format(FRAME_ID))
    os.makedirs(FRAME_DIR, exist_ok=True)

    data = np.load(FRAME_NPZ_PATH, allow_pickle=True)
    data_dict = data['arr_0'][FRAME_ID]['rs_D405']
    if isinstance(data_dict, dict):
        pass
    else:
        continue
    sam3d_out = {k: data_dict[k] for k in data_dict.keys()}
    print("Keys in SAM3D output:", sam3d_out.keys())

    np.savez_compressed(
        os.path.join(FRAME_DIR, "pose.npz"),
        translation=sam3d_out["translation"].cpu().numpy(),
        rotation=sam3d_out["rotation"].cpu().numpy(),
        scale=sam3d_out["scale"].cpu().numpy(),
    )

    # SAVE IOU + FITNESS 
    # iou_fitness = {
    #     "iou": float(np.asarray(sam3d_out["iou"])),
    #     "fitness": float(np.asarray(sam3d_out["fitness"])),
    # }

    # with open(os.path.join(FRAME_DIR, "iou_fitness.json"), "w") as f:
    #     json.dump(iou_fitness, f, indent=2)

    SKIP_KEYS = {"mesh", "gs", "iou", "fitness", "translation", "rotation", "scale"}

    for k, v in sam3d_out.items():
        if k in SKIP_KEYS:
            continue
        if isinstance(v, torch.Tensor):
            v = v.cpu().numpy()
        np.save(os.path.join(FRAME_DIR, f"{k}.npy"), v)


    mesh_data = sam3d_out["mesh"][0]

    vertices = mesh_data.vertices.detach().cpu().numpy()
    # scale vertices to original scale
    vertices = vertices * sam3d_out["scale"].cpu().numpy()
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


    gs = sam3d_out["gs"]
    gs.save_ply(os.path.join(FRAME_DIR, "gs.ply"))

    print(f"All SAM3D outputs saved in: {FRAME_DIR}")
