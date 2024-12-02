import logging
import sys
import numpy as np
import rcsss
from rcsss._core.hw import FR3Config, IKController
from rcsss.control.fr3_desk import FCI, Desk
from rcsss.control.utils import load_creds_fr3_desk
from rcsss.envs.base import RobotInstance
from rcsss.envs.factories import (
    get_urdf_path,
)
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

ROBOT_IP = "192.168.101.1"
ROBOT_INSTANCE = RobotInstance.HARDWARE
URDF_PATH = None

def main():
    user, pw = load_creds_fr3_desk()
    resource_manger = FCI(Desk(ROBOT_IP, user, pw), unlock=True, lock_when_done=False)
    with resource_manger:
        urdf_path = get_urdf_path(URDF_PATH, allow_none_if_not_found=False) #get urdf from site packages if not provided
        ik = rcsss.common.IK(urdf_path)
        robot = rcsss.hw.FR3(ROBOT_IP, ik)
        robot_cfg = FR3Config()
        robot_cfg.tcp_offset = rcsss.common.Pose(rcsss.common.FrankaHandTCPOffset())
        # robot_cfg.controller = IKController.robotics_library
        robot.set_parameters(robot_cfg)
        print(robot.get_cartesian_position(),"before moving")
        # define a rotation matrix with an inverted y and z axes
        rotation_matrix = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]]) #absolute rotation matrix
        translation = np.array([0, 0.03, 0]) # in ee frame
        intended_pose = robot.get_cartesian_position() * rcsss.common.Pose(translation=translation)
        print(intended_pose,"intended pose")
        intended_pose = rcsss.common.Pose(translation=intended_pose.translation(), rotation=rotation_matrix)
        robot.set_cartesian_position(
            intended_pose
        )
        print(robot.get_cartesian_position(),"after moving")
        # rotation_matrix = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]]) #absolute rotation matrix
        # translation = np.array([0.05, 0, 0]) # in ee frame
        # intended_pose = robot.get_cartesian_position() * rcsss.common.Pose(translation=translation)
        # intended_pose = rcsss.common.Pose(translation=intended_pose.translation(), rotation=rotation_matrix)
        # robot.set_cartesian_position(
        #     intended_pose
        # )
        # print(robot.get_cartesian_position(),"after moving")

if __name__ == "__main__":
    main()