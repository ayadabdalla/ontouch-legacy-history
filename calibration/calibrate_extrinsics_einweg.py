# move the robot to the aruco marker origin, aligned with its frame orientation wise, seen in the camera
# type python -m rcsss fr3 info 192.168.101.1 >/<this_dir>/robot_pose.txt in the terminal

import os
from time import sleep
import numpy as np
from rcsss.envs.base import RobotInstance

ROBOT_IP = "192.168.101.1"
ROBOT_INSTANCE = RobotInstance.HARDWARE
# replace this with a path to a robot urdf file if you dont have the utn models
URDF_PATH = None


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
    dir=os.path.dirname(os.path.abspath(__file__))
    print(dir)
    pose_txt = open(f"{dir}/robot_pose_{camera_name}.txt", "r").read()
    marker_txt = open(f"{dir}/marker_pose_{camera_name}.txt", "r").read()
    ee_to_robot = parse_pose_from_fci_info(pose_txt)
    marker_to_camera = parse_marker_to_camera(marker_txt)
    ee_to_marker = marker_to_ee = np.eye(4)
    marker_to_ee[2, 2] = -marker_to_ee[2, 2]  # invert the z-axis
    marker_to_ee[1, 1] = -marker_to_ee[
        1, 1
    ]  # invert the y-axis, depends on the robot orientation around z-axis
    marker_to_robot = ee_to_robot @ marker_to_ee
    camera_to_marker = np.linalg.inv(marker_to_camera)
    camera_to_world = camera_to_robot = marker_to_robot @ camera_to_marker
    return np.linalg.inv(camera_to_world)    


# Get the 4x4 matrix
if __name__ == "__main__":
    with open("robot_pose_bird-eye.txt", "r") as file:
        pose_txt = file.read()
    with open("marker_pose_bird-eye.txt", "r") as file:
        marker_txt = file.read()
    ee_to_robot = parse_pose_from_fci_info(pose_txt)
    marker_to_camera = parse_marker_to_camera(marker_txt)
    camera_to_world = compute_fixed_extrinsics("bird-eye")

    print(ee_to_robot)
    print(marker_to_camera)
    print(camera_to_world)
