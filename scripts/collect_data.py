from collections import deque
import logging
import traceback

import cv2
import numpy as np
import open3d as o3d
import rcsss
from rcsss._core.hw import FR3Config
from utils.threed_rendering import point_cloud_info, reconstruct_3d_from_observation, reconstruct_3d_hardware
from rcsss.control.fr3_desk import FCI, Desk, DummyResourceManager
from rcsss.control.utils import load_creds_fr3_desk
from rcsss.envs.base import ControlMode, RobotInstance
from rcsss.envs.factories import (
    default_fr3_hw_gripper_cfg,
    default_fr3_hw_robot_cfg,
    default_fr3_sim_gripper_cfg,
    default_fr3_sim_robot_cfg,
    default_mujoco_cameraset_cfg,
    default_realsense,
    fr3_hw_env,
    fr3_sim_env,
    get_urdf_path,
)

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# Create console handler and set level to info
ch = logging.StreamHandler()
ch.setLevel(logging.INFO)

# Create formatter
formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
ch.setFormatter(formatter)

# Add handler to logger
logger.addHandler(ch)

ROBOT_IP = "192.168.101.1"
ROBOT_INSTANCE = RobotInstance.SIMULATION


"""
Create a .env file in the same directory as this file with the following content:
FR3_USERNAME=<username on franka desk>
FR3_PASSWORD=<password on franka desk>
"""


def main():

    # initialize system in real or simulation mode
    if ROBOT_INSTANCE == RobotInstance.HARDWARE:
        user, pw = load_creds_fr3_desk()
        resource_manger = FCI(
            Desk(ROBOT_IP, user, pw), unlock=False, lock_when_done=False
        )
    else:
        resource_manger = DummyResourceManager()

    with resource_manger:
        if ROBOT_INSTANCE == RobotInstance.HARDWARE:
            env_rel = fr3_hw_env(
                ip=ROBOT_IP,
                control_mode=ControlMode.CARTESIAN_TQuart,
                robot_cfg=default_fr3_hw_robot_cfg(),
                collision_guard=True,
                gripper_cfg=default_fr3_hw_gripper_cfg(),
                max_relative_movement=0.5,
            )
        else:
            cameraset_cfg = default_mujoco_cameraset_cfg()
            cameraset_cfg.physical_units = True
            env_rel = fr3_sim_env(
                control_mode=ControlMode.CARTESIAN_TQuart,
                robot_cfg=default_fr3_sim_robot_cfg(),
                gripper_cfg=default_fr3_sim_gripper_cfg(),
                camera_set_cfg=cameraset_cfg,
                max_relative_movement=0.2,
            )
        env_rel.reset()

    # move 1cm in x direction (forward) and close gripper
    env_rel.get_wrapper_attr("sim").open_gui()
    act = {"tquart": [0, 0, 0, 0, 0, 0, 1], "gripper": 0}
    obs, reward, terminated, truncated, info = env_rel.step(act)
    # camera_names = ["bird-eye-cam", "side-cam", "front-cam", "rside-cam", "back-cam"] #free world with multiple cameras
    camera_names = ["wrist_0","wrist_1", "default_free"] # lab file
    # get rgb and depth images from the environment
    depth = obs["frames"]["wrist_1"]["depth"]
    rgb = obs["frames"]["wrist_1"]["rgb"]
    # show rgb and depth images
    cv2.imshow("rgb", rgb)
    cv2.imshow("depth", depth)
    cv2.waitKey()
    pcd = reconstruct_3d_from_observation(obs, env_rel, camera_names, logger, display=True)


if __name__ == "__main__":
    main()


###### some useful language

# for i in range(10):
#     # move 1cm in x direction (forward) and close gripper
#     act = {"tquart": [0.01, 0.02, 0, 0, 0, 0, 1], "gripper": 0}

#     obs, reward, terminated, truncated, info = env_rel.step(act)
#     if truncated or terminated:
#         logger.info("Truncated or terminated!")
#         return
# robot_state = env_rel.unwrapped.robot.get_cartesian_position().pose_matrix()
# relative_translation = HOME_POSE_MATRIX[:3, 3] - robot_state[:3, 3]
# relative_pose = hom2tq(absolute2relative_pose(HOME_POSE_MATRIX,robot_state))
# relative_pose[:3]=relative_translation
# act["tquart"]= relative_pose
# obs, reward, terminated, truncated, info = env_rel.step(act)
# # get camera information from the environment
# camera_info = env_rel.get_wrapper_attr("camera_set").config
# print(camera_info)

# get camera resolution from information
# ##################################### pseudo code
# # home robot
# move_robot_to_home(env_rel)
# ##scene perception
# threed_scene = convert_rgbd_to_3D(rgb,depth) # point cloud of the scene
# ##object detection
# objects = detect_objects(threed_scene) # list of objects with their poses
# grip_poses = get_grip_poses(objects) # list of poses where the robot can grip the object
