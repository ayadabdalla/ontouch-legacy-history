from collections import deque
import logging
import numpy as np
import rcsss
from rcsss._core.hw import FR3Config
from rcsss.control.fr3_desk import FCI, Desk
from rcsss.control.utils import load_creds_fr3_desk
from rcsss.envs.factories import default_realsense, get_urdf_path
from utils.threed_rendering import reconstruct_3d_hardware
from calibration.legacy.test_calibration_tools import WORLD_to_ROBOTONE_TRANSFORMATION, WORLD_to_ROBOTTWO_TRANSFORMATION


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
robots = []
ROBOT_IPS = ["192.168.101.1","192.168.102.1"]
user, pw = load_creds_fr3_desk()
pose_deque = deque()
robot_to_world_deque = deque()

def main():
    for robot_ip in ROBOT_IPS:
        resource_manger = FCI(Desk(robot_ip, user, pw), unlock=True, lock_when_done=False)
        with resource_manger:
            urdf_path = get_urdf_path(
                None, allow_none_if_not_found=False
            )  # get urdf from site packages if not provided
            ik = rcsss.common.IK(urdf_path)
            robot = rcsss.hw.FR3(robot_ip, ik)
            robot_cfg = FR3Config()
            robot_cfg.tcp_offset = rcsss.common.Pose(rcsss.common.FrankaHandTCPOffset()) * rcsss.common.Pose(translation=[0, 0, 0.068])
            robot.set_parameters(robot_cfg)
            robots.append(robot)
    for robot in robots:
        # get current robot pose to use with dynamic cameras
        pose = robot.get_cartesian_position()
        pose = pose.pose_matrix()
        pose_deque.append(pose)
        # create robot to world data, probably base on fixed measured transforms or from mujoco

    robot_to_world_deque.append(np.linalg.inv(np.array(WORLD_to_ROBOTONE_TRANSFORMATION)))
    robot_to_world_deque.append(np.linalg.inv(np.array(WORLD_to_ROBOTTWO_TRANSFORMATION)))

    all_cameras = {
        # "bird-eye": "243522070364",
        "wrist-one": "244222071045",
        # "wrist-two": "243522070385"
    }
    camera_set = default_realsense(all_cameras)
    cameras_dynamic_state = [False,True,True]
    cameras_dynamic_state = [True]
    pcd = reconstruct_3d_hardware(cameras=all_cameras, cameras_dynamic_state=cameras_dynamic_state, 
                                camera_set=camera_set,dynamic_poses=pose_deque, robot_to_world_poses=robot_to_world_deque,
                                    logger=logger, display=True)
    camera_set.stop()
if __name__ == "__main__":
    main()