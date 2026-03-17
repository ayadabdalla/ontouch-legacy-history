"""
Batch extraction of pose/mesh from SAM3D per-frame .npy outputs, then copies
mesh.ply and mesh.obj into the sibling sam3d_mesh/ folder.

For each recording that has a sam3D_output_rs_D405/ dir:
  1. Reads best_frames.json to find the clearest-view frame index.
  2. Extracts pose.npz, mesh.ply, mesh.obj from the matching .npy file into
     sam3D_output_rs_D405/per_frame/  (skipped if mesh.ply already exists there).
  3. Renames sam3d_mesh/mesh.obj -> mesh_old.obj (if present).
  4. Copies mesh.ply and mesh.obj into sam3d_mesh/.
"""

import json
import os
import shutil

import numpy as np
import torch
import trimesh

DATA_ROOT = "/mnt/air_lab_drive/ayad/ontouch_data"
CAM = "rs_D405"


def _find_extracted_dirs(root):
    for dirpath, dirnames, _ in os.walk(root):
        for d in sorted(dirnames):
            if d.startswith("extracted_"):
                yield os.path.join(dirpath, d)


def extract_mesh_pose(npy_path, out_dir):
    """Extract pose.npz, mesh.ply, mesh.obj from a per-frame SAM3D .npy file."""
    os.makedirs(out_dir, exist_ok=True)

    data = np.load(npy_path, allow_pickle=True)
    frame_entry = data.item()
    sam3d_out = frame_entry[CAM]

    # --- pose ---
    pose_dict = {}
    for k in ["translation", "rotation", "scale"]:
        if k in sam3d_out:
            v = sam3d_out[k]
            if torch.is_tensor(v):
                v = v.detach().cpu().numpy()
            pose_dict[k] = v
    if pose_dict:
        np.savez_compressed(os.path.join(out_dir, "pose.npz"), **pose_dict)

    # --- mesh ---
    mesh_data = sam3d_out["mesh"][0]
    vertices = mesh_data.vertices.detach().cpu().numpy() if torch.is_tensor(mesh_data.vertices) else mesh_data.vertices
    faces = mesh_data.faces.detach().cpu().numpy() if torch.is_tensor(mesh_data.faces) else mesh_data.faces
    colors = None
    if hasattr(mesh_data, "vertex_attrs") and mesh_data.vertex_attrs is not None:
        colors = mesh_data.vertex_attrs.detach().cpu().numpy() if torch.is_tensor(mesh_data.vertex_attrs) else mesh_data.vertex_attrs
        if colors.dtype.kind == "f":
            colors = (colors[:, :3] * 255).clip(0, 255).astype(np.uint8)

    mesh_obj = trimesh.Trimesh(vertices=vertices, faces=faces, vertex_colors=colors, process=False)
    mesh_obj.export(os.path.join(out_dir, "mesh.ply"))
    mesh_obj.export(os.path.join(out_dir, "mesh.obj"))


def copy_to_sam3d_mesh(per_frame_dir, sam3d_mesh_dir):
    """Copy mesh.ply and mesh.obj to sam3d_mesh/, renaming existing mesh.obj first."""
    os.makedirs(sam3d_mesh_dir, exist_ok=True)

    src_ply = os.path.join(per_frame_dir, "mesh.ply")
    src_obj = os.path.join(per_frame_dir, "mesh.obj")
    dst_obj = os.path.join(sam3d_mesh_dir, "mesh.obj")
    dst_obj_old = os.path.join(sam3d_mesh_dir, "mesh_old.obj")

    if os.path.exists(dst_obj) and not os.path.exists(dst_obj_old):
        os.rename(dst_obj, dst_obj_old)
        print(f"  [rename] mesh.obj -> mesh_old.obj")
    elif os.path.exists(dst_obj) and os.path.exists(dst_obj_old):
        # Both exist; overwrite dst_obj (mesh_old.obj already preserved)
        pass

    shutil.copy2(src_ply, os.path.join(sam3d_mesh_dir, "mesh.ply"))
    shutil.copy2(src_obj, dst_obj)
    print(f"  [copy] mesh.ply, mesh.obj -> {sam3d_mesh_dir}")


processed = skipped = errors = 0

for base_dir in _find_extracted_dirs(DATA_ROOT):
    sam3d_out_dir = os.path.join(base_dir, f"sam3D_output_{CAM}")
    if not os.path.isdir(sam3d_out_dir):
        continue

    best_json = os.path.join(base_dir, "best_frame_per_camera", "best_frames.json")
    if not os.path.exists(best_json):
        print(f"[warn] no best_frames.json: {base_dir}")
        continue
    with open(best_json) as f:
        best = json.load(f)
    if CAM not in best:
        print(f"[warn] {CAM} not in best_frames.json: {base_dir}")
        continue
    frame_idx = best[CAM]["frame_idx"]

    per_frame_dir = os.path.join(sam3d_out_dir, "per_frame")
    npy_path = os.path.join(per_frame_dir, f"frame_{frame_idx:06d}.npy")
    if not os.path.exists(npy_path):
        print(f"[warn] .npy not found (frame {frame_idx:06d}): {base_dir}")
        continue

    label = "/".join(base_dir.split(os.sep)[-3:])
    print(f"\n{label}")

    ply_path = os.path.join(per_frame_dir, "mesh.ply")
    if os.path.exists(ply_path):
        print(f"  [skip extract] mesh.ply already exists")
    else:
        try:
            extract_mesh_pose(npy_path, per_frame_dir)
            print(f"  [extracted] frame {frame_idx:06d}")
            processed += 1
        except Exception as e:
            print(f"  [error] extraction failed: {e}")
            errors += 1
            continue

    sam3d_mesh_dir = os.path.join(base_dir, "sam3d_mesh")
    try:
        copy_to_sam3d_mesh(per_frame_dir, sam3d_mesh_dir)
    except Exception as e:
        print(f"  [error] copy failed: {e}")
        errors += 1

print(f"\nDone. extracted={processed}  skipped={skipped}  errors={errors}")
