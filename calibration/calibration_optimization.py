# Import standard libraries
import numpy as np
import quaternion
import pyrealsense2 as rs
import hydra
from omegaconf import OmegaConf
import os
import rcsss
from rcsss._core.common import Pose
from rcsss._core.hw import FR3Config
from rcsss.control.fr3_desk import FCI, Desk
from rcsss.control.utils import load_creds_fr3_desk
from rcsss.envs.factories import default_realsense, get_urdf_path
from scipy.spatial.transform import Rotation as R



# Import repo modules
# from robot_io.cams.realsense.realsense import Realsense
# from robot_io.utils.utils import pos_orn_to_matrix
# from robot_io_ros.src.imagine2touch.robot_io_ros.robot_io_client import RobotClient
# from src.imagine2touch.localizers.aruco_cam_robot_world_localizer import (
#     FrameUtil,
# )  # used to get transforms in the experiment setting
# extract hard coded values from the calibration info in the new setting
from calibration.calibrate_extrinsics import WORLD_to_ROBOTONE_TRANSFORMATION, WORLD_to_ROBOTTWO_TRANSFORMATION
import time
import sys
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
FIXED_ROBOT_ORN = [0,np.pi,0]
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
        mat[:3, :3] = R.from_euler('xyz', orn).as_matrix()
    mat[:3, 3] = pos
    return mat
ROBOT_IP = "192.168.101.1"
URDF_PATH = None
user, pw = load_creds_fr3_desk()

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


def generate_step_pos(pos, r, initial_angle, orientation_steps, step, translation_step):
    pos_array = []
    for i in range(len(orientation_steps)):
        pos_array.append(
            [
                pos[0] - r * np.cos(initial_angle),
                pos[1] + r * np.sin(initial_angle),
                pos[2],
                1,
            ]
        )
        pos_array.append(
            [
                pos[0] - r * np.cos(initial_angle),
                pos[1] + r * np.sin(initial_angle),
                pos[2] + translation_step,
                1,
            ]
        )
        pos_array.append(
            [
                pos[0] - r * np.cos(initial_angle),
                pos[1] + r * np.sin(initial_angle),
                pos[2] - translation_step,
                1,
            ]
        )
        pos_array.append(
            [
                pos[0] - r * np.cos(initial_angle),
                pos[1] + r * np.sin(initial_angle) + translation_step,
                pos[2],
                1,
            ]
        )
        pos_array.append(
            [
                pos[0] - r * np.cos(initial_angle),
                pos[1] + r * np.sin(initial_angle) - translation_step,
                pos[2],
                1,
            ]
        )
        pos_array.append(
            [
                pos[0] - r * np.cos(initial_angle) + translation_step,
                pos[1] + r * np.sin(initial_angle),
                pos[2],
                1,
            ]
        )
        pos_array.append(
            [
                pos[0] - r * np.cos(initial_angle) - translation_step,
                pos[1] + r * np.sin(initial_angle),
                pos[2],
                1,
            ]
        )
        initial_angle += step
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

# constants
WORLD_IN_MARKER = pos_orn_to_matrix(
    [0, 0, 0], [0, 0, 0]
)  # used to move wrist cam to the world marker, origin at pencil drawn co-ordinates
MARKER_IN_WORLD = inverse_transform(WORLD_IN_MARKER)
pose_in_world = [0, 0, 0.2, 1]

if __name__ == "__main__":
    # OmegaConf.register_new_resolver("path", lambda x: os.path.abspath(x))
    # hydra.initialize("./conf", version_base=None)
    # cfg = hydra.compose("wrist.yaml")
    single = False

    # #initialize devices
    resource_manger = FCI(Desk(ROBOT_IP, user, pw), unlock=True, lock_when_done=False)
    with resource_manger:
        urdf_path = get_urdf_path(
            None, allow_none_if_not_found=False
        )  # get urdf from site packages if not provided
        ik = rcsss.common.IK(urdf_path)
        robot = rcsss.hw.FR3(ROBOT_IP, ik)
        robot_cfg = FR3Config()
        robot_cfg.tcp_offset = rcsss.common.Pose(rcsss.common.FrankaHandTCPOffset()) * rcsss.common.Pose(translation=[0, 0, 0.068])
        robot.set_parameters(robot_cfg)
        all_cameras = {
            "wrist-one": "244222071045",
        }
        camera_set = default_realsense(all_cameras)
        camera_set.start()
        camera_set.wait_for_frames()

    start_pos = robot.get_cartesian_position().pose_matrix()[:3, 3]
    start_rot = robot.get_cartesian_position().pose_matrix()[:3, :3]

    i = 0
    transforms = []
    if not single:
        poses = generate_step_pos(
            pose_in_world,
            0.15,
            0,
            orientation_steps=generate_step_orientation(0, np.pi / 4, 0.02),
            step=0.04,
            translation_step=0.02,
        )
        orns = generate_step_orientation(0, np.pi / 4, 0.02)
        views = zip(poses, orns)
    else:
        views = zip([[0, 0, 0.1, 1]], [FIXED_ROBOT_ORN])
    for pose, orn in views:
        world_pose_in_robot = WORLD_IN_ROBOT.dot(pose)
        print(pose)
        print(orn)
    sys.exit()
    #     try:
    #         robot.set_cartesian_position(Pose(translation=world_pose_in_robot[:3], rotation=eulertoquat(orn)))
    #         wait_until_stable_joint_velocities(robot)
    #     except Exception as e:
    #         time.sleep(1)
    #         if (
    #             np.linalg.norm(
    #                 robot.get_cartesian_position().pose_matrix()[:3, 3] - world_pose_in_robot[:3], 2
    #             )
    #             > 0.01
    #         ):
    #             print("failed to get view, pos error is: ")
    #             print(
    #                 np.linalg.norm(
    #                     robot.get_cartesian_position().pose_matrix()[:3, 3] - world_pose_in_robot[:3], 2
    #                 )
    #             )
    #             continue
    #         else:
    #             print("got view within the following tolerance: ")
    #             print(
    #                 np.linalg.norm(
    #                     robot.get_cartesian_position().pose_matrix()[:3, 3] - world_pose_in_robot[:3], 2
    #                 )
    #             )
    #             pass
    #     #

    #     # ###############################transforms calculator from scene###########################################
    #     frame_util = FrameUtil(
    #         robot, camera
    #     )  # here you initialized a camera program thread
    #     frame_util.start()
    #     rgb, dep = frame_util.camera.get_image()  # here you get the latest image
    #     # show current image
    #     # cv2.imshow("image",rgb[:, :, ::-1])
    #     # cv2.imshow("depth",dep)
    #     # cv2.waitKey(0)

    #     # ####################wait for transforms to be calculated###############################################
    #     while frame_util._T_camera_in_socket is None:
    #         print("transform is none")
    #         continue
    #     print("transform calculated")
    #     time.sleep(0.1)
    #     T_tcp_in_robot = robot.get_tcp_pose()
    #     T_wcamera_in_tcp = inverse_transform(T_tcp_in_robot).dot(
    #         WORLD_IN_ROBOT.dot(frame_util._T_camera_in_socket)
    #     )
    #     # #####################################################################################################

    #     # ########Save transform###############
    #     frame_util.stop()
    #     frame_util.wait()
    #     transforms.append(T_wcamera_in_tcp)
    #     print(f"transform {i} recorded")
    #     i = i + 1
    #     # #####################################
    # transforms = np.mean(transforms, axis=0)
    # np.save(
    #     f"{cfg.save_directory}/wcamera_tcp_transform", transforms, allow_pickle=True
    # )
    # print("saved_transform")