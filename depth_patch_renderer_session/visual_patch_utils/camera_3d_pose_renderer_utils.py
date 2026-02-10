import numpy as np
from depth_patch_renderer_session.visual_patch_utils.math_renderer_utils import rmat_to_quat_wxyz
import logging

def parse_orbbec_pose(payload, CAMERA_TO_WORLD):
    """
    if camera to world is none, assume input is already in world frame
    """
    val = payload
    if isinstance(val, (list, tuple)) or (isinstance(val, np.ndarray) and val.dtype == object):
        if len(val) == 2: # maybe [T, {fitness:..., success:..., ...}]
            T = np.asarray(val[0])
            if T.shape == (4, 4):
                if CAMERA_TO_WORLD is None:
                    Tw = T
                else:
                    Tw = CAMERA_TO_WORLD @ T
                R, t = Tw[:3, :3], Tw[:3, 3]
                return t, rmat_to_quat_wxyz(R)
            else:
                logging.warning("orbbec[0] not 4x4 (shape %s); skipping", getattr(T, "shape", None))
                return None, None
        try: # maybe directly a 4x4 array
            T = np.asarray(val)
            if T.shape == (4, 4):
                if CAMERA_TO_WORLD is None:
                    Tw = T
                else:                    
                    Tw = CAMERA_TO_WORLD @ T
                R, t = Tw[:3, :3], Tw[:3, 3]
                return t, rmat_to_quat_wxyz(R)
        except Exception:
            pass

    if isinstance(val, dict):
        if "T" in val:
            T = np.asarray(val["T"])
        elif "pose" in val:
            T = np.asarray(val["pose"])
        elif "pos" in val and "quat" in val:
            pos = np.asarray(val["pos"]).reshape(3)
            q   = np.asarray(val["quat"]).reshape(4)  # assume wxyz
            return pos, q
        else:
            return None, None

        if T.shape == (4, 4):
            if CAMERA_TO_WORLD is None:
                Tw = T
            else:
                Tw = CAMERA_TO_WORLD @ T
            R, t = Tw[:3, :3], Tw[:3, 3]
            return t, rmat_to_quat_wxyz(R)
        return None, None

    T = np.asarray(val) # not a list/tuple/dict, or np.ndarray of objects try to parse directly as array
    if T.shape == (4, 4):
        if CAMERA_TO_WORLD is None:
            Tw = T
        else:
            Tw = CAMERA_TO_WORLD @ T
        R, t = Tw[:3, :3], Tw[:3, 3]
        return t, rmat_to_quat_wxyz(R)

    return None, None

def load_sam3d_poses(recon_path, recon_keys, camera_to_world: None):
    """
    Returns:
        poses_by_key[key][t] = (p, q, fitness, meta)
        T = number of frames (dense timeline length)
    """

    poses_by_key = {k: [] for k in recon_keys}

    try:
        recon = np.load(recon_path, allow_pickle=True)
    except Exception as e:
        logging.warning("Failed to load reconstructor poses: %s", e)
        return poses_by_key, 0

    # SAM3D output is stored as a dict: frame_index -> output
    try:
        sam_dict = recon.item()
    except Exception:
        logging.warning("Recon file is not a SAM3D dict.")
        return poses_by_key, 0

    # ---- convert frame keys to int safely ----
    frame_map = {}
    for k, v in sam_dict.items():
        try:
            frame_map[int(k)] = v
        except Exception:
            continue

    if not frame_map:
        logging.warning("No valid SAM3D frames found.")
        return poses_by_key, 0

    max_frame = max(frame_map.keys())

    # ---- build dense timeline with None for missing frames ----
    for t in range(max_frame + 1):
        entry = frame_map.get(t, None)

        for key in recon_keys:
            # defaults: NO POSE for this frame
            p = None
            q = None
            fitness = float("nan")
            meta = {"success":False} 

            # SAM3D pose exists for this frame
            if entry is not None and isinstance(entry, dict):
                if "pose_matrix" in entry:
                    payload = {
                        "T": entry["pose_matrix"],
                        "fitness": -1.0, # dummy fitness
                        "success": False, # dummy success
                    }

                    p, q = parse_orbbec_pose(payload, camera_to_world) # TODO: orbbec format

                    if p is not None and q is not None:
                        meta = {"success": True} # mark success if pose parsed

            poses_by_key[key].append((p, q, fitness, meta))

    T = max((len(v) for v in poses_by_key.values()), default=0) # length of longest object trajectory per key(camera)

    logging.info(
        "Loaded SAM3D recon poses (frames=%d, keys=%s)",
        T,
        list(poses_by_key.keys())
    )

    return poses_by_key, T

def load_recon_poses(recon_path, recon_keys, CAMERA_TO_WORLD_DICT):
    """
    poses_by_key[key][t] = (p, q, fitness, meta_dict)
    T = max frames
    """
    poses_by_key = {k: [] for k in recon_keys}
    try:
        recon = np.load(recon_path, allow_pickle=True)
        n = len(recon)
    except Exception as e:
        logging.warning("Failed to load reconstructor poses: %s", e)
        return poses_by_key, 0


    for i in range(n):
        entry = recon[i]
        for k in recon_keys:
            p = q = None
            fitness = float("nan")
            meta = {}
            payload = entry.get(k, None) if isinstance(entry, dict) else None
            camera_to_world = CAMERA_TO_WORLD_DICT.get(k, None)
            try:
                # expected: [T_4x4, {fitness:..., success:..., ...}]
                if isinstance(payload, (list, tuple)) and len(payload) == 2 and isinstance(payload[1], dict):
                    raw_pose, info = payload
                    meta = dict(info)
                    try:
                        fitness = float(info.get("fitness", float("nan")))
                    except Exception:
                        fitness = float("nan")
                    p, q = parse_orbbec_pose(raw_pose, camera_to_world)

                elif isinstance(payload, dict):
                    # allow {"T":..., "fitness":..., ...}
                    meta = {kk: vv for kk, vv in payload.items() if kk not in ("T", "pose", "pos", "quat")}
                    if "fitness" in payload:
                        try:
                            fitness = float(payload["fitness"])
                        except Exception:
                            fitness = float("nan")
                    p, q = parse_orbbec_pose(payload, camera_to_world)

                elif payload is not None:
                    p, q = parse_orbbec_pose(payload, camera_to_world)

            except Exception as e:
                logging.debug("Pose parse failed for key '%s' at frame %d: %s", k, i, e)

            poses_by_key[k].append((p, q, fitness, meta))

    T = max((len(v) for v in poses_by_key.values()), default=0)

    # optional sanity
    for k, seq in poses_by_key.items():
        valid = [pqfm for pqfm in seq if pqfm[0] is not None]
        if len(valid) >= 2:
            diffs = [np.linalg.norm(valid[i][0] - valid[i-1][0]) for i in range(1, len(valid))]
            if np.max(diffs) < 1e-6:
                logging.warning("Poses for '%s' appear constant (max Δpos < 1e-6).", k)
    logging.info("Loaded recon keys: %s (frames %d)", list(poses_by_key.keys()), T)
    return poses_by_key, T

# def load_recon_poses(recon_path, recon_keys, CAMERA_TO_WORLD):
#     """
#     NEW FORMAT (frame-wise list):

#     frames[t] = {
#         cam_key: frame_dict | None
#     }

#     Returns:
#         poses_by_key[key][t] = (p, q, dummy_fitness, meta)
#         Tr = number of frames
#     """

#     poses_by_key = {k: [] for k in recon_keys}

#     # Load SAM3D output (frame-wise list)
#     try:
#         frames = np.load(recon_path, allow_pickle=True)
#     except Exception as e:
#         logging.warning("Failed to load SAM3D file: %s", e)
#         return poses_by_key, 0

#     Tr = len(frames)

#     for t in range(Tr):
#         frame_entry = frames[t]

#         for cam_key in recon_keys:
#             p = q = None
#             meta = {"success": False}

#             if isinstance(frame_entry, dict):
#                 cam_data = frame_entry.get(cam_key, None)

#                 if isinstance(cam_data, dict) and "pose_matrix" in cam_data:
#                     p, q = parse_orbbec_pose(
#                         {"T": cam_data["pose_matrix"]},
#                         CAMERA_TO_WORLD
#                     )

#                     if p is not None and q is not None:
#                         meta["success"] = True

        
#             poses_by_key[cam_key].append((p, q, 0.0, meta))

#     logging.info(
#         "Loaded SAM3D recon poses (frames=%d, cameras=%s)",
#         Tr,
#         list(poses_by_key.keys())
#     )

#     return poses_by_key, Tr



def series_is_fully_valid(series):
    return all(p is not None and q is not None for (p, q, f, m) in series)

def best_pose_by_fitness(poses_by_key, keys, t):
    best = (None, None, None, float("nan"), {})  # key, p, q, f, meta
    best_fit = -np.inf
    for k in keys:
        # print(f"Looking at key: {k}", "Poses_by_key:", poses_by_key)
        seq = poses_by_key.get(k, [])
        # print(seq)
        if not seq or t >= len(seq): continue
        p, q, f, meta = seq[t]
        if p is None or q is None: continue
        score = f if np.isfinite(f) else -np.inf
        # tie-breaker: prefer success=True on equal fitness
        succ = bool(meta.get("success", False))
        if score > best_fit or (score == best_fit and succ and not bool(best[4].get("success", False))):
            best = (k, p, q, f, meta)
            best_fit = score
    return best  #TODO for multiple cameras

