import numpy as np
from scipy.spatial.transform import Rotation as R
import time
# from rcsss.control.utils import load_creds_fr3_desk
from calibration.calibrate_extrinsics import (
    WORLD_to_ROBOTONE_TRANSFORMATION,
    WORLD_to_ROBOTTWO_TRANSFORMATION,
)


def np_quat_to_scipy_quat(quat):
    """wxyz to xyzw"""
    return np.array([quat.x, quat.y, quat.z, quat.w])


def eulertoquat(xyz):
    # Create a rotation object from Euler angles specifying axes of rotation
    rot = R.from_euler("xyz", xyz, degrees=False)
    # Convert to quaternions
    rot_quat = rot.as_quat()
    return rot_quat


WORLD_IN_ROBOT = np.array(WORLD_to_ROBOTONE_TRANSFORMATION)
FIXED_ROBOT_ORN = [0, np.pi, 0]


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
    if isinstance(orn, np.quaternion):
        orn = np_quat_to_scipy_quat(orn)
        mat[:3, :3] = R.from_quat(orn).as_matrix()
    elif len(orn) == 4:
        mat[:3, :3] = R.from_quat(orn).as_matrix()
    elif len(orn) == 3:
        mat[:3, :3] = R.from_euler("xyz", orn).as_matrix()
    mat[:3, 3] = pos
    return mat


ROBOT_IP = "192.168.101.1"
URDF_PATH = None

def generate_step_orientation(roll, tilt_angle, step):
    ORN_array = []
    yaw = 0
    pitch = -tilt_angle + np.pi
    while yaw <= tilt_angle and pitch - np.pi <= 0:
        ORN_array.append([yaw, pitch, roll])
        yaw += step
        pitch += step

    yaw = tilt_angle
    pitch = 0 + np.pi
    while yaw >= 0 and pitch - np.pi <= tilt_angle:
        ORN_array.append([yaw, pitch, roll])
        yaw -= step
        pitch += step

    yaw = 0
    pitch = tilt_angle + np.pi
    while yaw >= -tilt_angle and pitch - np.pi >= 0:
        ORN_array.append([yaw, pitch, 0])
        yaw -= step
        pitch -= step

    # yaw = -tilt_angle
    # pitch = 0 + np.pi
    # while yaw <= 0 and pitch - np.pi >= -tilt_angle:
    #     ORN_array.append([yaw / 3, pitch, 0])
    #     yaw += step
    #     pitch -= step

    return ORN_array


def generate_step_pos(
    pos, r, pos_initial_angle, orientation_steps, pos_angular_step, pos_translation_step
):
    pos_angle = pos_initial_angle
    pos_array = []
    for _ in range(orientation_steps):
        pos_array.append(
            [
                pos[0] - r * np.cos(pos_angle),
                pos[1] + r * np.sin(pos_angle),
                pos[2],
                1,
            ]
        )
        pos_array.append(
            [
                pos[0] - r * np.cos(pos_angle),
                pos[1] + r * np.sin(pos_angle),
                pos[2] + pos_translation_step,
                1,
            ]
        )
        pos_array.append(
            [
                pos[0] - r * np.cos(pos_angle),
                pos[1] + r * np.sin(pos_angle),
                pos[2] - pos_translation_step,
                1,
            ]
        )
        pos_array.append(
            [
                pos[0] - r * np.cos(pos_angle),
                pos[1] + r * np.sin(pos_angle) + pos_translation_step,
                pos[2],
                1,
            ]
        )
        pos_array.append(
            [
                pos[0] - r * np.cos(pos_angle),
                pos[1] + r * np.sin(pos_angle) - pos_translation_step,
                pos[2],
                1,
            ]
        )
        pos_array.append(
            [
                pos[0] - r * np.cos(pos_angle) + pos_translation_step,
                pos[1] + r * np.sin(pos_angle),
                pos[2],
                1,
            ]
        )
        pos_array.append(
            [
                pos[0] - r * np.cos(pos_angle) - pos_translation_step,
                pos[1] + r * np.sin(pos_angle),
                pos[2],
                1,
            ]
        )
        pos_angle += pos_angular_step
    return pos_array


def wait_until_stable_joint_velocities(robot):
    # wait for joint velocity to be very close to 0
    print(robot.get_state())
    while True:
        # if np.all(np.abs(robot.get_state()["joint_velocities"]) < 1e-3):
        #     break
        if robot.get_state().is_arrived():
            break
        time.sleep(0.1)
        print("waiting for robot to stop moving")
        # print(robot.get_state()["joint_velocities"])
