import os
import cv2
import numpy as np
import math
from utils.transformations import qua2mat, rt2hom
from utils.robot import WORLD_to_ROBOTONE, WORLD_to_ROBOTTWO

def calculate_intrinsic_matrix(cam_fovy: float, resolution: np.ndarray) -> np.ndarray:
    """
    Compute the intrinsic camera matrix based on field of view and image resolution.
    
    Args:
        cam_fovy (float): The field of view of the camera in the y direction (in degrees).
        resolution (np.ndarray): The resolution of the camera image as a numpy array [width, height].
    
    Returns:
        np.ndarray: The intrinsic camera matrix.
    """
    fy = fx = (
        0.5 / math.tan(cam_fovy * math.pi / 360.0) * resolution[1]
    )  # Focal lengths
    cx, cy = resolution[0] / 2, resolution[1] / 2  # Principal point (image center)

    return np.array([[-fx, 0, cx], [0, fy, cy], [0, 0, 1]])  # negative fx is mujoco specific


def parse_pose_from_fci_info(input_str):
    lines = input_str.strip().split("\n")
    matrix = []
    for line in lines[2:6]:  # Skip the first line (header)
        row = [float(x) for x in line.split()]
        matrix.append(row)
    return np.array(matrix)


def parse_marker_to_camera(input_str):
    """
    Parses a string representation of a 4x4 matrix and converts it to a NumPy array.
    Args:
        input_str (str): A string representation of a 4x4 matrix, where elements are 
                         separated by spaces and rows are separated by newlines. 
                         The string may contain square brackets.
    Returns:
        np.ndarray: A 4x4 NumPy array representing the matrix.
    """
    # Remove brackets and split the string into individual elements
    matrix_str = input_str.replace("[", "").replace("]", "").replace("\n", "")
    matrix_list = matrix_str.split()
    # Convert the list of strings to a NumPy array and reshape it to 4x4
    matrix = np.array(matrix_list, dtype=float).reshape(4, 4)
    return np.array(matrix)


def compute_fixed_extrinsics(camera_name, i=0):
    camera_name = camera_name.split("_")[0]
    repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    marker_txt = open(f"{repo_dir}/calibration/marker_pose_{camera_name}_{i}.txt", "r").read()
    marker_to_camera = parse_marker_to_camera(marker_txt)
    return marker_to_camera

def compute_wrist_camera_extrinsics(camera_name, i=0, wrist_id=1):
    """
    Computes the extrinsic transformation matrix from the camera to the end-effector (EE) of a robot's wrist.
    Args:
        camera_name (str): The name of the camera. Any underscore and the following characters in the camera name will be removed.
        i (int, optional): Index to differentiate between multiple calibration files. Defaults to 0.
        wrist_id (int, optional): Identifier for the wrist. 1 for the first wrist, any other value for the second wrist. Defaults to 1.
    Returns:
        np.ndarray: The transformation matrix from the camera to the end-effector (EE).
    Raises:
        FileNotFoundError: If the marker pose or robot pose files are not found.
        ValueError: If the transformation matrices cannot be parsed or inverted.
    Notes:
        - The function reads marker and robot pose data from text files located in the calibration directory.
        - The transformation matrices are parsed and computed using helper functions `parse_marker_to_camera` and `parse_pose_from_fci_info`.
        - The function assumes the existence of predefined transformation constants `WORLD_to_ROBOTONE_TRANSFORMATION` and `WORLD_to_ROBOTTWO_TRANSFORMATION`.
    """
    
    repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    camera_name = camera_name.split("_", 1)[0]
    marker_txt = open(f"{repo_dir}/calibration/marker_pose_{camera_name}_{i}.txt", "r").read()
    robot_pose_txt = open(f"{repo_dir}/calibration/robot_pose_{camera_name}_{i}.txt", "r").read()
    marker_to_camera = parse_marker_to_camera(marker_txt)
    camera_to_marker = np.linalg.inv(marker_to_camera)
    if wrist_id == 1:
        marker_to_robot = WORLD_to_ROBOTONE
    else:
        marker_to_robot = WORLD_to_ROBOTTWO
    ee_to_robot = parse_pose_from_fci_info(robot_pose_txt)
    robot_to_ee = np.linalg.inv(ee_to_robot)
    camera_to_ee = robot_to_ee @ marker_to_robot @ camera_to_marker
    return camera_to_ee