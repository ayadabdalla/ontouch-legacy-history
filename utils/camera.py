import numpy as np
import math
import mujoco as mj
from utils.transformations import qua2mat, rt2hom, get_body_transformation


def get_camera_index(model, camera_name):
    """Retrieve the index of the camera based on its name."""
    return mj.mj_name2id(model, mj.mjtObj.mjOBJ_CAMERA, camera_name)


def get_camera_transformation(data, camera_id):
    """Retrieve the transformation matrix for the world relative to the camera."""
    camera_position = data.cam_xpos[camera_id] # camera position in world frame
    camera_rotation = data.cam_xmat[camera_id].reshape(3, 3) # rotation of camera in the world frame
    camera_rotation = -camera_rotation #
    camera_rotation[:, 1] = -camera_rotation[:, 1]  # align the z axis of the camera with its lens direction, keeping a right-hand coordinate system
    return np.linalg.inv(rt2hom(camera_rotation, camera_position))  # world to camera transformation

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
