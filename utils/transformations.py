
# Some of these utilities are taken from robot_io TODO: add link to robot_io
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

def qua2mat(quat):
    """Convert quaternion to rotation matrix."""
    return R.from_quat(quat).as_matrix()


def np_quat_to_scipy_quat(quat):
    """wxyz to xyzw"""
    return np.array([quat.x, quat.y, quat.z, quat.w])


def eulertoquat(xyz):
    # Create a rotation object from Euler angles specifying axes of rotation
    rot = R.from_euler("xyz", xyz, degrees=False)
    # Convert to quaternions
    rot_quat = rot.as_quat()
    return rot_quat


def inverse_transform(tf):
    inv = np.eye(4)
    inv[:3, :3] = tf[:3, :3].T
    inv[:3, 3] = -inv[:3, :3].dot(tf[:3, 3])
    return inv


def pos_orn_to_matrix(pos, orn):
    """
    :param pos: np.array of shape (3,)
    :param orn: np.array of shape (4,) -> quaternion xyzw
                np.quaternion -> quaternion wxyz
                np.array of shape (3,) -> euler angles xyz
    :return: 4x4 homogeneous transformation
    """
    mat = np.eye(4)
    # if isinstance(orn, np.quaternion): #TODO: handle np.quatrenion
    #     orn = np_quat_to_scipy_quat(orn)
    #     mat[:3, :3] = R.from_quat(orn).as_matrix()
    if len(orn) == 4:
        mat[:3, :3] = R.from_quat(orn).as_matrix()
    elif len(orn) == 3:
        mat[:3, :3] = R.from_euler("xyz", orn).as_matrix()
    mat[:3, 3] = pos
    return mat

def matrix_to_pos_orn(mat):
    """
    :param mat: 4x4 homogeneous transformation
    :return: tuple(position: np.array of shape (3,), orientation: np.array of shape (4,) -> quaternion xyzw)
    """
    orn = R.from_matrix(mat[:3, :3]).as_quat()
    pos = mat[:3, 3]
    return pos, orn