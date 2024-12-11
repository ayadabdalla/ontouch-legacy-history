# move the robot's ee to the aruco marker origin, align the marker to the robot frame orientation wise
# make sure the marker is seen in the camera, check the orientation of the robot ee relative to the robot
# type python -m rcsss fr3 info 192.168.101.1 >/<this_dir>/robot_pose.txt in the terminal

import os
import sys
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
WORLD_to_ROBOTONE = [0.59, -0.01, 0] # Marker in the table center is world frame
WORLD_to_ROBOTONE_ROTATION = np.eye(3)
WORLD_to_ROBOTTWO = [0.615, 0.01, 0] # Marker in the table center is world frame
WORLD_to_ROBOTTWO_ROTATION = np.eye(3)
WORLD_to_ROBOTTWO_ROTATION[1, 1] = -1  # Invert the y-axis
WORLD_to_ROBOTTWO_ROTATION[0, 0] = -1  # Invert the y-axis
WORLD_to_ROBOTTWO_TRANSFORMATION = rt2hom(WORLD_to_ROBOTTWO_ROTATION, WORLD_to_ROBOTTWO)
WORLD_to_ROBOTONE_TRANSFORMATION = rt2hom(WORLD_to_ROBOTONE_ROTATION, WORLD_to_ROBOTONE)

# Create a logger
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)
# activate the logger
logger.addHandler(logging.StreamHandler())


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


def compute_fixed_extrinsics(camera_name, i=0):
    # get directory of the current file
    camera_name = camera_name.split("_")[0]
    repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    marker_txt = open(f"{repo_dir}/calibration/marker_pose_{camera_name}_{i}.txt", "r").read()
    marker_to_camera = parse_marker_to_camera(marker_txt)
    camera_to_marker = np.linalg.inv(marker_to_camera)
    return np.linalg.inv(camera_to_marker)

def compute_wrist_camera_extrinsics(camera_name, i=0, wrist_id=1):
    repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    camera_name = camera_name.split("_", 1)[0]  # remove any underscore and the following characters in the camera name
    marker_txt = open(f"{repo_dir}/calibration/marker_pose_{camera_name}_{i}.txt", "r").read()
    robot_pose_txt = open(f"{repo_dir}/calibration/robot_pose_{camera_name}_{i}.txt", "r").read()
    marker_to_camera = parse_marker_to_camera(marker_txt)
    camera_to_marker = np.linalg.inv(marker_to_camera)
    if wrist_id == 1:
        marker_to_robot = WORLD_to_ROBOTONE_TRANSFORMATION
    else:
        marker_to_robot = WORLD_to_ROBOTTWO_TRANSFORMATION
    ee_to_robot = parse_pose_from_fci_info(robot_pose_txt)
    robot_to_ee = np.linalg.inv(ee_to_robot)
    camera_to_ee = robot_to_ee @ marker_to_robot @ camera_to_marker
    return camera_to_ee

# Get the 4x4 matrix
if __name__ == "__main__":
    # camera_to_ee = compute_wrist_camera_extrinsics("wrist")
    world_to_camera = compute_fixed_extrinsics("bird-eye")
    wcamera_to_ee_two = compute_wrist_camera_extrinsics("wrist-two", wrist_id=2)
    wcamera_to_ee = compute_wrist_camera_extrinsics("wrist-one")
    logger.debug("world to camera bird-eye: %s", world_to_camera)
    logger.debug("wrist camera to ee: %s", wcamera_to_ee)
    logger.debug("wrist camera to ee two: %s", wcamera_to_ee_two)