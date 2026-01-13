import numpy as np
from depth_patch_renderer_session.visual_patch_utils.math_renderer_utils import rmat_to_quat_wxyz
import logging

def parse_orbbec_pose(payload, CAMERA_TO_WORLD):
    """
    if camera to world is none, assume input is already in world frame
    """
    val = payload
    if isinstance(val, (list, tuple)) or (isinstance(val, np.ndarray) and val.dtype == object):
        if len(val) == 2:
            T = np.asarray(val[0])
            if T.shape == (4, 4):
                # Tw = CAMERA_TO_WORLD @ T
                if CAMERA_TO_WORLD is None:
                    Tw = T
                else:
                    Tw = CAMERA_TO_WORLD @ T
                R, t = Tw[:3, :3], Tw[:3, 3]
                return t, rmat_to_quat_wxyz(R)
            else:
                logging.warning("orbbec[0] not 4x4 (shape %s); skipping", getattr(T, "shape", None))
                return None, None
        try:
            T = np.asarray(val)
            if T.shape == (4, 4):
                # Tw = CAMERA_TO_WORLD @ T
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
            # Tw = CAMERA_TO_WORLD @ T
            if CAMERA_TO_WORLD is None:
                Tw = T
            else:
                Tw = CAMERA_TO_WORLD @ T
            R, t = Tw[:3, :3], Tw[:3, 3]
            return t, rmat_to_quat_wxyz(R)
        return None, None

    T = np.asarray(val)
    if T.shape == (4, 4):
        # Tw = CAMERA_TO_WORLD @ T
        if CAMERA_TO_WORLD is None:
            Tw = T
        else:
            Tw = CAMERA_TO_WORLD @ T
        R, t = Tw[:3, :3], Tw[:3, 3]
        return t, rmat_to_quat_wxyz(R)

    return None, None


def load_recon_poses(recon_path, recon_keys, camera_to_world_flag):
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
            meta = {"success":True}

            # SAM3D pose exists for this frame
            if entry is not None and isinstance(entry, dict):
                if "pose_matrix" in entry:
                    payload = {
                        "T": entry["pose_matrix"],
                        "fitness": 1.0,
                        "success": True,
                    }

                    p, q = parse_orbbec_pose(payload, camera_to_world_flag)

                    if p is not None and q is not None:
                        fitness = 1.0
                        meta = {"success": True}

            poses_by_key[key].append((p, q, fitness, meta))

    T = max((len(v) for v in poses_by_key.values()), default=0)

    logging.info(
        "Loaded SAM3D recon poses (frames=%d, keys=%s)",
        T,
        list(poses_by_key.keys())
    )

    return poses_by_key, T


def series_is_fully_valid(series):
    return all(p is not None and q is not None for (p, q, f, m) in series)

def best_pose_by_fitness(poses_by_key, keys, t):
    best = (None, None, None, float("nan"), {})  # key, p, q, f, meta
    best_fit = -np.inf
    for k in keys:
        seq = poses_by_key.get(k, [])
        if not seq or t >= len(seq): continue
        p, q, f, meta = seq[t]
        if p is None or q is None: continue
        score = f if np.isfinite(f) else -np.inf
        # tie-breaker: prefer success=True on equal fitness
        succ = bool(meta.get("success", False))
        if score > best_fit or (score == best_fit and succ and not bool(best[4].get("success", False))):
            best = (k, p, q, f, meta)
            best_fit = score
    return best
