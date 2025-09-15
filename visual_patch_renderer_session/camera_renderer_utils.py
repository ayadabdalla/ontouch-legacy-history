import numpy as np
from math_renderer_utils import rmat_to_quat_wxyz
import logging

def parse_orbbec_pose(payload, CAMERA_TO_WORLD):
    val = payload
    if isinstance(val, (list, tuple)) or (isinstance(val, np.ndarray) and val.dtype == object):
        if len(val) == 2:
            T = np.asarray(val[0])
            if T.shape == (4, 4):
                Tw = CAMERA_TO_WORLD @ T
                R, t = Tw[:3, :3], Tw[:3, 3]
                return t, rmat_to_quat_wxyz(R)
            else:
                logging.warning("orbbec[0] not 4x4 (shape %s); skipping", getattr(T, "shape", None))
                return None, None
        try:
            T = np.asarray(val)
            if T.shape == (4, 4):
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
            Tw = CAMERA_TO_WORLD @ T
            R, t = Tw[:3, :3], Tw[:3, 3]
            return t, rmat_to_quat_wxyz(R)
        return None, None

    T = np.asarray(val)
    if T.shape == (4, 4):
        Tw = CAMERA_TO_WORLD @ T
        R, t = Tw[:3, :3], Tw[:3, 3]
        return t, rmat_to_quat_wxyz(R)

    return None, None