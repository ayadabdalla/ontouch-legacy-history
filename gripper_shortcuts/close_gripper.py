import rcsss
from rcsss.control.fr3_desk import FCI, Desk
from rcsss.control.utils import load_creds_fr3_desk

ROBOT_IP = "192.168.104.1"
user, pw = load_creds_fr3_desk()
resource_manger = FCI(Desk(ROBOT_IP, user, pw), unlock=True, lock_when_done=False)
with resource_manger:
    gripper_cfg = rcsss.hw.FHConfig()
    gripper = rcsss.hw.FrankaHand(ROBOT_IP, gripper_cfg)
    gripper.grasp()

