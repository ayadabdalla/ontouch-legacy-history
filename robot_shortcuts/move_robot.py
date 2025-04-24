import logging
import sys
import numpy as np
import rcsss
from rcsss._core.hw import FR3Config, IKController
from rcsss.control.fr3_desk import FCI, Desk
from rcsss.control.utils import load_creds_fr3_desk
from rcsss.envs.base import RobotInstance
from rcsss.envs.factories import get_urdf_path

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# Set up logging to output to console
console_handler = logging.StreamHandler(sys.stdout)
console_handler.setLevel(logging.INFO)
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)
logger.addHandler(console_handler)


ROBOT_IP = "192.168.104.1"
ROBOT_INSTANCE = RobotInstance.HARDWARE

def main():
    user, pw = load_creds_fr3_desk()
    logger.info("Initializing FCI...")
    resource_manger = FCI(Desk(ROBOT_IP, user, pw), unlock=True, lock_when_done=False, guiding_mode_when_done=False)
    logger.info("Initialized FCI, Connecting to robot...")
    with resource_manger:
        logger.info("Connected to robot.")
        urdf_path = get_urdf_path(urdf_path=None, allow_none_if_not_found=False) #get urdf from site packages if not provided
        ik = rcsss.common.IK(urdf_path)
        robot = rcsss.hw.FR3(ROBOT_IP, ik)
        robot_cfg = FR3Config()
        robot_cfg.controller = IKController.robotics_library
        robot_cfg.tcp_offset = rcsss.common.Pose(rcsss.common.FrankaHandTCPOffset()) * rcsss.common.Pose(translation=[0, 0, 0])
        robot.set_parameters(robot_cfg)
        logger.info("Robot parameters set.")
        print(robot.get_cartesian_position(),"current pose")


        rotation_matrix = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]]) #absolute rotation matrix for robot ee looking down, camera forward
        absolute_z = 0.1 #cm
        intended_pose = rcsss.common.Pose(translation=[0.45,0.01,absolute_z], rotation=rotation_matrix) #absolute pose for robot ee looking down, camera forward
        
        print(intended_pose,"intended pose")
        robot.set_cartesian_position(intended_pose)
        print(robot.get_cartesian_position(),"pose after moving")

if __name__ == "__main__":
    main()