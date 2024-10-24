import sys
import numpy as np
import math
import mujoco as mj
from utils.transformations import qua2mat, rt2hom, get_body_transformation


def get_camera_index(model, camera_name):
    """Retrieve the index of the camera based on its name."""
    return mj.mj_name2id(model, mj.mjtObj.mjOBJ_CAMERA, camera_name)


def get_camera_transformation(data, camera_id):
    """Retrieve the transformation matrix for the world to camera."""
    camera_position = data.cam_xpos[camera_id] # camera position in world frame
    camera_rotation = data.cam_xmat[camera_id].reshape(3, 3) # rotation of camera in the world frame
    camera_rotation = -camera_rotation #
    camera_rotation[:, 1] = -camera_rotation[:, 1]  # align the z axis of the camera with its lens direction, keeping a right-hand coordinate system
    return np.linalg.inv(rt2hom(camera_rotation, camera_position))  # world to camera transformation

def get_camera_body_transformation(model, camera_id):
    """Retrieve the transformation matrix for the world to camera. Move two bodies up the hierarchy."""
    camera_position = model.cam_pos0[camera_id] # camera position in world frame
    camera_rotation = model.cam_mat0[camera_id].reshape(3, 3) # rotation of camera in the world frame
    camera_rotation = -camera_rotation #
    camera_rotation[:, 1] = -camera_rotation[:, 1]  # align the z axis of the camera with its lens direction, keeping a right-hand coordinate system

    #get camera body id
    camera_body_id = model.cam_bodyid[camera_id]
    #get the body id of the parent body
    parent_body_id = model.body_parentid[camera_body_id]
    # get body transformation
    body_0_to_body_1 = model.body_pos[parent_body_id] # body 0 to body 1 transformation
    body_0_to_body_1_rot = qua2mat(model.body_quat[parent_body_id]) # body 0 to body 1 rotation
    body_0_to_body_1 = rt2hom(body_0_to_body_1_rot, body_0_to_body_1) # body 0 to body 1 transformation

    camera_to_body_0 = rt2hom(camera_rotation, camera_position) # camera to body 0 transformation
    camera_to_body_1 = body_0_to_body_1 @ camera_to_body_0 # camera to body 1 transformation
    return np.linalg.inv(camera_to_body_1)  # world to camera transformation

def calculate_intrinsic_matrix(cam_fovy, resolution):
    """
    Compute the intrinsic camera matrix based on field of view and image resolution.
    """
    fy = fx = (
        0.5 / math.tan(cam_fovy * math.pi / 360.0) * resolution[1]
    )  # Focal lengths
    cx, cy = resolution[0] / 2, resolution[1] / 2  # Principal point (image center)

    return np.array([[-fx, 0, cx], [0, fy, cy], [0, 0, 1]]) # negative fx is mujoco specific

def compute_camera_matrices(env, camera_name):
    """Compute both the extrinsic and intrinsic matrices for a given camera."""
    model = env.get_wrapper_attr("sim").model
    data = env.get_wrapper_attr("sim").data

    # Get camera index and body information
    camera_index = get_camera_index(model, camera_name)

    # Compute camera body-to-camera transformation
    extrinsic_matrix = get_camera_transformation(data, camera_index)

    # Retrieve the resolution from the model
    resolution = get_camera_resolution(env)

    # Compute intrinsic matrix using field of view and resolution
    cam_fovy = model.cam_fovy[camera_index]
    intrinsic_matrix = calculate_intrinsic_matrix(cam_fovy, resolution)

    return extrinsic_matrix, intrinsic_matrix


def get_camera_resolution(env):
    """Retrieve the camera resolution from the environment."""
    cameras_info = env.get_wrapper_attr("camera_set").config
    resolution = np.asarray(
        [cameras_info.resolution_width, cameras_info.resolution_height]
    )
    return resolution
