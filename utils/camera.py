import numpy as np
import math
import mujoco as mj
from utils.transformations import qua2mat, rt2hom


def get_camera_index(model: mj.MjModel, camera_name: str) -> int:
    """
    Retrieve the index of the camera based on its name.
    
    Args:
        model (mj.MjModel): The MuJoCo model containing the camera.
        camera_name (str): The name of the camera.
    
    Returns:
        int: The index of the camera. Returns -1 if the camera is not found.
    """
    return mj.mj_name2id(model, mj.mjtObj.mjOBJ_CAMERA, camera_name)


def get_camera_transformation(data: mj.MjData, camera_id: int) -> np.ndarray:
    """
    Retrieve the transformation matrix for the world to camera.
    
    Args:
        data (mj.MjData): The MuJoCo data containing the camera information.
        camera_id (int): The index of the camera.
    
    Returns:
        np.ndarray: The world to camera transformation matrix.
    """
    camera_position = data.cam_xpos[camera_id]
    camera_rotation = data.cam_xmat[camera_id].reshape(3, 3)
    camera_rotation = -camera_rotation
    camera_rotation[:, 1] = -camera_rotation[:, 1]
    return np.linalg.inv(rt2hom(camera_rotation, camera_position))


def get_camera_body_transformation(model: mj.MjModel, camera_id: int) -> np.ndarray:
    """
    Retrieve the transformation matrix for the parent body of the camera to the camera.
    
    Args:
        model (mj.MjModel): The MuJoCo model containing the camera.
        camera_id (int): The index of the camera.
    
    Returns:
        np.ndarray: The the parent body of the camera to the camera transformation matrix.
    """
    camera_position = model.cam_pos[camera_id]  # camera point position in camera body frame
    camera_rotation = qua2mat(model.cam_quat[camera_id])  # rotation of camera in the camera body frame
    camera_point_to_camera_body = rt2hom(camera_rotation, camera_position)
    camera_body_id = model.cam_bodyid[camera_id]
    camerabody_to_body_pos = model.body_pos[camera_body_id]
    camerabody_to_body_rot = qua2mat(model.body_quat[camera_body_id])
    camerabody_to_body = rt2hom(camerabody_to_body_rot, camerabody_to_body_pos)
    camera_point_to_body =  camerabody_to_body @ camera_point_to_camera_body
    return np.linalg.inv(camera_point_to_body)  # camera body parent body to camera transformation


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


def compute_camera_matrices(env: object, camera_name: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute both the extrinsic and intrinsic matrices for a given camera in a MuJoCo environment.
    
    Args:
        env (object): The MuJoCo environment object.
        camera_name (str): The name of the camera.
    
    Returns:
        tuple[np.ndarray, np.ndarray]: A tuple containing the extrinsic and intrinsic matrices.
    """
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


def get_camera_resolution(env: object) -> np.ndarray:
    """
    Retrieve the camera resolution from the gym environment.
    
    Args:
        env (object): The MuJoCo environment object.
    
    Returns:
        np.ndarray: The resolution of the camera as a numpy array [width, height].
    """
    cameras_info = env.get_wrapper_attr("camera_set").config
    resolution = np.asarray(
        [cameras_info.resolution_width, cameras_info.resolution_height]
    )
    return resolution
