# move the robot's ee to the aruco marker origin, align the marker to the robot frame orientation wise
# make sure the marker is seen in the camera, check the orientation of the robot ee relative to the robot
# type python -m rcsss fr3 info 192.168.101.1 >/<this_dir>/robot_pose.txt in the terminal

import os
from time import sleep
import numpy as np
from rcsss.envs.base import RobotInstance

from utils.transformations import rt2hom
import logging

ROBOT_IP = "192.168.101.1"
ROBOT_INSTANCE = RobotInstance.HARDWARE
# replace this with a path to a robot urdf file if you dont have the utn models
URDF_PATH = None
# camera_name="bird-eye"
camera_name = "wrist"

# Create a logger
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

# Create a file handler and set the log level
file_handler = logging.FileHandler("calibration.log")
file_handler.setLevel(logging.DEBUG)

# Create a formatter and add it to the file handler
formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
file_handler.setFormatter(formatter)

# Add the file handler to the logger
logger.addHandler(file_handler)


def parse_pose_from_fci_info(input_str):
    lines = input_str.strip().split("\n")
    matrix = []
    for line in lines[2:6]:  # Skip the first line (header)
        row = [float(x) for x in line.split()]
        matrix.append(row)
    return np.array(matrix)


def parse_marker_to_camera(input_str):
    # Remove brackets and split the string into individual elements
    matrix_str = input_str.replace("[", "").replace("]", "").replace("\n", "")
    matrix_list = matrix_str.split()
    # Convert the list of strings to a NumPy array and reshape it to 4x4
    matrix = np.array(matrix_list, dtype=float).reshape(4, 4)
    return np.array(matrix)


def compute_fixed_extrinsics(camera_name):
    """robot frame is world frame,
    robot pose is when the ee is at the aruco marker origin,
      looking down, seen in the camera"""
    # get directory of the current file
    camera_name = camera_name.split("_")[0]
    dir = os.path.dirname(os.path.abspath(__file__))
    pose_txt = open(f"{dir}/robot_pose_{camera_name}.txt", "r").read()
    marker_txt = open(f"{dir}/marker_pose_{camera_name}.txt", "r").read()
    ee_to_robot = parse_pose_from_fci_info(pose_txt)
    marker_to_camera = parse_marker_to_camera(marker_txt)
    ee_to_marker = marker_to_ee = np.eye(4)
    marker_to_ee[2, 2] = -marker_to_ee[2, 2]  # invert the z-axis
    marker_to_ee[1, 1] = -marker_to_ee[
        1, 1
    ]  # invert the y-axis, depends on the robot orientation around z-axis
    # change to account also for translation offset if needed
    marker_to_robot = ee_to_robot @ marker_to_ee
    camera_to_marker = np.linalg.inv(marker_to_camera)
    camera_to_world = camera_to_robot = marker_to_robot @ camera_to_marker
    return np.linalg.inv(camera_to_world)


def compute_wrist_camera_extrinsics(camera_name):
    dir = os.path.dirname(os.path.abspath(__file__))
    camera_name = camera_name.split("_")[
        0
    ]  # remove any underscore and the following characters in the camera name
    marker_txt = open(f"{dir}/marker_pose_{camera_name}.txt", "r").read()
    robot_pose_txt = open(f"{dir}/robot_pose_{camera_name}.txt", "r").read()
    ee_to_robot = parse_pose_from_fci_info(robot_pose_txt)
    marker_to_ee_translation = np.array([0, 0, (ee_to_robot[2, 3])])
    logger.debug("marker to ee translation: %s", marker_to_ee_translation)
    ee_to_marker_rotation = marker_to_ee_rotation = ee_to_robot[:3, :3]
    marker_to_ee = rt2hom(marker_to_ee_rotation, marker_to_ee_translation)
    marker_to_camera = parse_marker_to_camera(marker_txt)
    camera_to_marker = np.linalg.inv(marker_to_camera)
    logger.debug(
        "determinant of camera to ee rotation: %s", np.linalg.det(camera_to_marker)
    )  # get determinant of the matrix
    camera_to_ee = marker_to_ee @ camera_to_marker
    return camera_to_ee


# Get the 4x4 matrix
if __name__ == "__main__":
    camera_to_ee = compute_wrist_camera_extrinsics("wrist")
    logger.debug("camera to ee: %s", camera_to_ee)
