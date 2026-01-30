import os
import cv2
import numpy as np


ROOT_DIR = "/mnt/air_lab_drive/ayad/soft_objects"
cam = "orbbec"  # "orbbec", "rs_D405", "rs_D435"

DEPTH_SCALE = 1000.0 if cam != "rs_D405" else 10000.0

MAX_HEIGHT_M = 0.7        # 70 cm
MIN_MASK_PIXELS = 50     # mask quality threshold
MIN_MESH_MEAN_Z = 0.01    # mesh height threshold


def is_valid_frame(sam_out, mask_path, depth_frame, frame_idx, strawberry):
    print(f"\n[CHECK] {strawberry} | frame {frame_idx}")

    # ---------- 1. MASK CHECK ---------- #
    if not os.path.exists(mask_path):
        print("  Mask file missing")
        return False

    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        print(" Mask unreadable")
        return False

    mask = mask > 0
    mask_pixels = np.count_nonzero(mask)

    if mask_pixels < MIN_MASK_PIXELS:
        print(f" Mask too small ({mask_pixels} pixels)")
        return False

    print(f" Mask OK ({mask_pixels} pixels)")

    # ---------- 2. HEIGHT CHECK ---------- #
    z = depth_frame.astype(np.float32) / DEPTH_SCALE
    z[(~np.isfinite(z)) | (z <= 0)] = np.nan

    masked_z = z[mask]
    if masked_z.size == 0:
        print("No valid depth under mask")
        return False


    # ---------- 3. MESH CHECK ---------- #
    mesh_list = sam_out.get("mesh", None)
    if mesh_list is None or len(mesh_list) == 0:
        print("   Mesh missing")
        return False

    mesh_obj = mesh_list[0]
    if not hasattr(mesh_obj, "vertices"):
        print("   Mesh has no vertices attribute")
        return False

    verts = mesh_obj.vertices
    verts = verts.detach().cpu().numpy()
    if verts.size == 0:
        print("   Mesh vertices empty")
        return False

    z_mesh = verts[:, 2]
    z_mesh = z_mesh[np.isfinite(z_mesh)]

    if len(z_mesh) == 0:
        print("   Mesh Z invalid")
        return False

    mean_z = np.mean(z_mesh)
    # if mean_z <= MIN_MESH_MEAN_Z:
    #     print(f"   Mesh mean Z too small ({mean_z:.4f})")
    #     return False

    print(f"  Mesh OK (mean Z = {mean_z:.4f})")
    print(" FRAME VALID")

    return True


STRAWBERRY_DIRS = sorted(
    d for d in os.listdir(ROOT_DIR)
    if d.startswith("Strawberry_")
)

for strawberry in STRAWBERRY_DIRS:

    strawberry_path = os.path.join(ROOT_DIR, strawberry)
    extracted_dirs = [
        d for d in os.listdir(strawberry_path)
        if d.startswith("extracted_recording")
    ]

    if not extracted_dirs:
        continue

    BASE_DIR = os.path.join(strawberry_path, extracted_dirs[0])
    OUT_DIR = os.path.join(BASE_DIR, f"sam3D_output_{cam}")
    MASK_DIR = os.path.join(BASE_DIR, "sam3_masks")

    # depth path
    if cam == "orbbec":
        DEPTH_PATH = os.path.join(BASE_DIR, "orbbec_depth_data", "orbbec_depth_data.npy")
    elif cam == "rs_D405":
        DEPTH_PATH = os.path.join(BASE_DIR, "rsD405_depth_data", "rsD405_depth_data.npy")
    else:
        DEPTH_PATH = os.path.join(BASE_DIR, "rsD435_depth_data", "rsD435_depth_data.npy")

    all_frames_path = os.path.join(OUT_DIR, "sam3D_all_frames.npy")
    if not os.path.exists(all_frames_path):
        print(f"[SKIP] sam3D_all_frames.npy missing for {strawberry}")
        continue

    BEST_MESH_DIR = os.path.join(OUT_DIR, "best_mesh")
    os.makedirs(BEST_MESH_DIR, exist_ok=True)

    # best_mesh_path = os.path.join(BEST_MESH_DIR, "best_mesh.npy")
    best_scale_path = os.path.join(BEST_MESH_DIR, "best_scale.npy")
    metadata_path = os.path.join(BEST_MESH_DIR, "metadata.npy")
    best_mesh_path = os.path.join(BEST_MESH_DIR, "best_mesh_from_glb.obj")

    if os.path.exists(best_mesh_path):
        print(f"[SKIP] Best mesh already exists for {strawberry}")
        continue

    depth_all = np.load(DEPTH_PATH, allow_pickle=True)
    all_frames = np.load(all_frames_path, allow_pickle=True)

    found = False

    for frame_idx, frame_entry in enumerate(all_frames):

        sam_out = frame_entry.get(cam, None)
        if sam_out is None:
            continue

        mask_path = os.path.join(MASK_DIR, f"{frame_idx:05d}_mask.png")
        depth_frame = depth_all[frame_idx]

        if not is_valid_frame(
            sam_out,
            mask_path,
            depth_frame,
            frame_idx,
            strawberry,
        ):
            continue

        import trimesh

        # ---------- 1. OBJ from GLB mesh ---------- #
        glb_mesh = sam_out.get("glb", None)
        if glb_mesh is None:
            print("  GLB mesh missing, skipping frame")
            continue

        obj_from_glb_path = os.path.join(BEST_MESH_DIR, "best_mesh_from_glb.obj")
        glb_mesh.export(obj_from_glb_path)
        print(f"  OBJ (from glb) saved -> {obj_from_glb_path}")


        # ---------- 2. OBJ from MeshExtractResult ---------- #
        mesh_list = sam_out.get("mesh", None)
        mesh_obj = mesh_list[0]

        # vertices (torch → numpy)
        verts = mesh_obj.vertices
        verts = verts.detach().cpu().numpy()

        # faces / triangles
        if hasattr(mesh_obj, "faces"):
            faces = mesh_obj.faces
        elif hasattr(mesh_obj, "triangles"):
            faces = mesh_obj.triangles
        else:
            print("  MeshExtractResult has no faces, skipping OBJ-from-mesh")
            continue

        faces = faces.detach().cpu().numpy()

        mesh_from_result = trimesh.Trimesh(
            vertices=verts,
            faces=faces,
            process=False
        )

        obj_from_mesh_path = os.path.join(BEST_MESH_DIR, "best_mesh_from_mesh.obj")
        mesh_from_result.export(obj_from_mesh_path)
        print(f"  OBJ (from mesh) saved -> {obj_from_mesh_path}")


        np.save(best_scale_path, sam_out.get("scale", None))

        metadata = {
            "strawberry": strawberry,
            "camera": cam,
            "frame_index": frame_idx,
            "height_95_percentile_m": float(
                np.nanpercentile(
                    depth_frame.astype(np.float32) / DEPTH_SCALE, 95
                )
            ),
            "pose_matrix": sam_out.get("pose_matrix", None),
        }

        np.save(metadata_path, metadata)

        print(f"\n[FOUND] {strawberry} → BEST FRAME = {frame_idx}")
        found = True
        break


