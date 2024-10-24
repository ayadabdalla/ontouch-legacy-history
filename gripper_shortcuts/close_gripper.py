import logging
import rcsss
from rcsss._core.hw import FR3Config
from rcsss.control.fr3_desk import FCI, Desk
from rcsss.control.utils import load_creds_fr3_desk
from rcsss.envs.base import RobotInstance
from rcsss.envs.factories import get_urdf_path

ROBOT_IP = "192.168.101.1"
ROBOT_INSTANCE = RobotInstance.HARDWARE
# replace this with a path to a robot urdf file if you dont have the utn models
URDF_PATH = None

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)
logger.addHandler(logging.StreamHandler())

user, pw = load_creds_fr3_desk()
print(user, pw)
resource_manger = FCI(Desk(ROBOT_IP, user, pw), unlock=True, lock_when_done=False)
with resource_manger:
    urdf_path = get_urdf_path(URDF_PATH, allow_none_if_not_found=False)
    ik = rcsss.common.IK(urdf_path)
    robot = rcsss.hw.FR3(ROBOT_IP, ik)
    robot_cfg = FR3Config()
    robot.set_parameters(robot_cfg)
    gripper_cfg = rcsss.hw.FHConfig()
    gripper = rcsss.hw.FrankaHand(ROBOT_IP, gripper_cfg)
    gripper.grasp()