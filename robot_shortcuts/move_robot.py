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
    resource_manger = FCI(Desk(ROBOT_IP, user, pw), unlock=False, lock_when_done=False, guiding_mode_when_done=False)
    logger.info("Initialized FCI, Connecting to robot...")
    with resource_manger:
        logger.info("Connected to robot.")
        urdf_path = get_urdf_path(urdf_path=None, allow_none_if_not_found=False) #get urdf from site packages if not provided
        ik = rcsss.common.IK(urdf_path)
        robot = rcsss.hw.FR3(ROBOT_IP, ik)
        robot_cfg = FR3Config()
        robot_cfg.controller = IKController.robotics_library
        robotics_library_tcp_offset = 0.185 #measured from flange to finger tip, automatically applied by the internal controller.
        robot_cfg.tcp_offset = rcsss.common.Pose(rcsss.common.FrankaHandTCPOffset()) * rcsss.common.Pose(translation=[0, 0, robotics_library_tcp_offset])
        robot.set_parameters(robot_cfg)
        logger.info("Robot parameters set.")
        # define a starting pose for the handover
        rotation_matrix = np.array([
            [-0.00617474, -0.999715, 0.023071],
            [0.0317128, -0.0232556, -0.999226],
            [0.999478, -0.00543832, 0.0318473]
        ])
        handover_pose = rcsss.common.Pose(translation=[0.59,0.18,0.24], rotation=rotation_matrix) #absolute pose for robot ee looking down, camera forward
        robot.set_cartesian_position(handover_pose)
        # current_pose = robot.get_cartesian_position()
        # print(current_pose,"current pose")
        # relative_pose_in_tcp_frame = [0,0,0.4]
        # forward_translation = np.dot(rotation_matrix, relative_pose_in_tcp_frame) + current_pose.translation()
        # forward_pose = rcsss.common.Pose(translation=forward_translation, rotation=rotation_matrix)
        # robot.set_cartesian_position(forward_pose)

        # pose_translation = current_pose.translation()
        # pose_rotation = current_pose.pose_matrix()[:3, :3]
        # pose_translation[2] = 0
        # pose_translation[0] = 0.5
        # pose = rcsss.common.Pose(translation=pose_translation, rotation=pose_rotation)
        # try:
        #     robot.set_cartesian_position(pose)
        # except rcsss.exceptions.FrankaControlException as e:
        #     logger.error("FrankaControlException: %s", e)
        #     robot.automatic_error_recovery()
        # print(forward_pose,"intended relative pose")

if __name__ == "__main__":
    main()