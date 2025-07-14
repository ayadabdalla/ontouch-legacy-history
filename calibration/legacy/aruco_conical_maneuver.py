# Import standard libraries
import logging
import os
import sys
import time
import cv2
import numpy as np

# Import repo modules
from calibration.aruco_detector import ArucoDetector
from utils.robot import (
    FIXED_ROBOT_ORN,
    ROBOT_IP,
    WORLD_to_ROBOTONE,
    WORLD_to_ROBOTTWO,
    generate_step_orientation,
    generate_step_pos,
    wait_until_stable_joint_velocities,
)
from utils.transformations import eulertoquat

# Import rcsss modules
import rcsss
from rcsss._core.hw import FR3Config, IKController
from rcsss.control.fr3_desk import FCI, Desk
from rcsss.control.utils import load_creds_fr3_desk
from rcsss.envs.factories import default_realsense, get_urdf_path

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)
logger.addHandler(logging.StreamHandler())

# constants
POSE_IN_WORLD = [0, 0, 0.35, 1]
user, pw = load_creds_fr3_desk()
repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


if __name__ == "__main__":
    # script variables
    cam_marker_transforms = {}
    tcp_robot_transforms = {}
    for i in range(1, 7):
        cam_marker_transforms[i] = []
        tcp_robot_transforms[i] = []
    single = False

    # initialize devices
    resource_manger = FCI(Desk(ROBOT_IP, user, pw), unlock=True, lock_when_done=False)
    with resource_manger:
        camera_name = "wrist-two"
        if not os.path.exists(f"{repo_dir}/calibration/data/{camera_name}"):
            os.makedirs(f"{repo_dir}/calibration/data/{camera_name}")
        urdf_path = get_urdf_path(
            urdf_path=None, allow_none_if_not_found=False
        )
        ik = rcsss.common.IK(
            urdf_path
        )
        robot = rcsss.hw.FR3(ROBOT_IP, ik)
        robot_cfg = FR3Config()
        robot_cfg.controller = IKController.robotics_library
        robot_cfg.tcp_offset = rcsss.common.Pose(
            rcsss.common.FrankaHandTCPOffset()
        ) * rcsss.common.Pose(translation=[0, 0, 0.068])
        robot.set_parameters(robot_cfg)
        camera_dict = {
            "wrist-two": "243522070385",
        }
        camera_set = default_realsense(camera_dict)
        camera_set.start()
        camera_set.wait_for_frames()

    # initialize system
        marker_detector = ArucoDetector(
            camera_set=camera_set,
            marker_size=0.05,
            marker_dict="aruco.DICT_4X4_250",
            marker_id=None,
            camera_dict=camera_dict,
            camera_name=camera_name,
            visualize=False,
        )
        start_pos = robot.get_cartesian_position().pose_matrix()[:3, 3]
        start_rot = robot.get_cartesian_position().pose_matrix()[:3, :3]
        logger.info(f"start_pos: {start_pos}")
        logger.info(f"start_rot: {start_rot}")

        # start system
        if not single:
            orns = generate_step_orientation(
                roll=np.pi, tilt_angle=np.pi / 4, angular_step=0.05
            )
            poses = generate_step_pos(
                POSE_IN_WORLD, r=0.05, pos_initial_angle=0, steps_nu=len(orns),disturbance_step=0.01
            )
            if len(poses) == len(orns) * 7: #generated poses have controlled noise
                orns = np.repeat(orns, 7, axis=0)
            views_in_world = zip(poses, orns)
        else:
            views_in_world = zip([POSE_IN_WORLD], [FIXED_ROBOT_ORN])
        for j,(pose_in_world, orn) in enumerate(views_in_world):
            logger.info(f"Progress: {j+1}/{len(orns)}")
            pose_in_robot = WORLD_to_ROBOTTWO.dot(pose_in_world)
            try:
                robot.set_cartesian_position(
                    rcsss.common.Pose(
                        translation=pose_in_robot[:3],
                        quaternion=eulertoquat(orn[:3]),
                    )
                )
                wait_until_stable_joint_velocities(robot)
            except Exception as e:
                print(f"An unexpected error occurred: {e}")
                robot.automatic_error_recovery()
                continue
            frameset = camera_set.get_latest_frames()
            depth = frameset.frames["wrist-two"].camera.depth.data
            color = frameset.frames["wrist-two"].camera.color.data

            # # detect markers and store data
            # for i, camera_name in enumerate(camera_dict.keys()):
            #     for marker_id in range(1, 7):
            #         marker_detector.marker_id = marker_id
            #         pose = marker_detector.estimate_pose()
            #         if pose is not None:
            #             cam_marker_transforms[marker_id].append(pose)
            #             pose_in_robot = robot.get_cartesian_position().pose_matrix()
            #             tcp_robot_transforms[marker_id].append(pose_in_robot)
            #         np.save(
            #             f"{repo_dir}/calibration/data/{camera_name}/wcamera_marker_transforms_{marker_id}",
            #             cam_marker_transforms[marker_id],
            #             allow_pickle=True,
            #         )
            #         np.save(
            #             f"{repo_dir}/calibration/data/{camera_name}/robot_tcp_transforms_{marker_id}",
            #             tcp_robot_transforms[marker_id],
            #             allow_pickle=True,
            #         )
        #finalize script
        camera_set.stop()
        logger.info("Done!")
