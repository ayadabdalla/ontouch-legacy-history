# move the robot to the aruco marker origin, aligned with its frame orientation wise, seen in the camera
# type python -m rcsss fr3 info 192.168.101.1 >/<this_dir>/robot_pose.txt in the terminal

import logging
import sys
from time import sleep

import cv2
import numpy as np
import pyrealsense2 as rs
import rcsss
from rcsss._core.hw import FR3Config
from rcsss.control.fr3_desk import FCI, Desk
from rcsss.control.utils import load_creds_fr3_desk
from rcsss.envs.base import RobotInstance
from rcsss.envs.factories import get_urdf_path, default_realsense
from utils.threeD_rendering import reconstruct_3d_hardware

ROBOT_IP = "192.168.101.1"
ROBOT_INSTANCE = RobotInstance.HARDWARE
# replace this with a path to a robot urdf file if you dont have the utn models
URDF_PATH = None

def parse_matrix(input_str):
    lines = input_str.strip().split('\n')
    matrix = []
    for line in lines[2:6]:  # Skip the first line (header)
        row = [float(x) for x in line.split()]
        matrix.append(row)
    return np.array(matrix)
with open("robot_pose.txt", "r") as file:
    pose_txt = file.read()

# Get the 4x4 matrix
matrix = parse_matrix(pose_txt)

# Display the matrix
print("4x4 matrix:")
print(matrix)