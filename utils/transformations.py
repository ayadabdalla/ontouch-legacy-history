
import numpy as np
from scipy.spatial.transform import Rotation as R

def rt2hom(R, t):
    """Convert rotation matrix and translation vector to homogeneous transformation matrix."""
    hom = np.eye(4)
    hom[:3, :3] = R
    hom[:3, 3] = t
    return hom

def mat2quat(mat):
    """Convert rotation matrix to quaternion."""
    quat = R.from_matrix(mat).as_quat()
    return quat

def hom2tq(mat):
    """Convert homogeneous transformation matrix to translation and quaternion."""
    return np.concatenate((mat[:3, 3], mat2quat(mat[:3, :3])))

def get_body_transformation(data, body_id):
    """Retrieve the transformation matrix for a given body."""
    body_position = data.xpos[body_id]
    body_rotation = data.xmat[body_id].reshape(3, 3)
    return rt2hom(body_rotation, body_position)

def qua2mat(quat):
    """Convert quaternion to rotation matrix."""
    return R.from_quat(quat).as_matrix()