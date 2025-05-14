import logging
import sys
import numpy as np
import rcsss
from rcsss._core.hw import FR3Config, IKController
from rcsss.control.fr3_desk import FCI, Desk
from rcsss.control.utils import load_creds_fr3_desk
from rcsss.envs.base import RobotInstance
from rcsss.envs.factories import get_urdf_path
from scipy.spatial.transform import Rotation as R

# from phantomtouch.overlay_robot import filter_trajectories, normal_up_to_quaternion

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# Set up logging to output to console
console_handler = logging.StreamHandler(sys.stdout)
console_handler.setLevel(logging.INFO)
formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
console_handler.setFormatter(formatter)
logger.addHandler(console_handler)


ROBOT_IP = "192.168.104.1"
ROBOT_INSTANCE = RobotInstance.HARDWARE

def smooth_quaternions(quaternions, window_size=5):
    pad = window_size // 2
    padded = np.pad(quaternions, ((pad, pad), (0, 0)), mode="edge")
    smoothed = np.zeros_like(quaternions)

    for i in range(len(quaternions)):
        window = padded[i:i+window_size]

        # Ensure continuity: flip quaternions to the same hemisphere
        for j in range(1, window.shape[0]):
            if np.dot(window[j], window[j - 1]) < 0:
                window[j] = -window[j]

        avg = np.mean(window, axis=0)
        avg /= np.linalg.norm(avg)
        smoothed[i] = avg

    return smoothed



def moving_average(data, window_size=5):
    pad_width = window_size // 2
    if data.ndim == 1:
        padded = np.pad(data, (pad_width,), mode="edge")
        kernel = np.ones(window_size) / window_size
        return np.convolve(padded, kernel, mode="valid")
    else:
        padded = np.pad(data, ((pad_width, pad_width), (0, 0)), mode="edge")
        kernel = np.ones(window_size) / window_size
        return np.array([
            np.convolve(padded[:, i], kernel, mode="valid")
            for i in range(data.shape[1])
        ]).T
    


def main():
    user, pw = load_creds_fr3_desk()
    logger.info("Initializing FCI...")
    resource_manger = FCI(
        Desk(ROBOT_IP, user, pw),
        unlock=False,
        lock_when_done=False,
        guiding_mode_when_done=False,
    )
    logger.info("Initialized FCI, Connecting to robot...")
    with resource_manger:
        logger.info("Connected to robot.")
        urdf_path = get_urdf_path(
            urdf_path=None, allow_none_if_not_found=False
        )  # get urdf from site packages if not provided
        ik = rcsss.common.IK(urdf_path)
        robot = rcsss.hw.FR3(ROBOT_IP, ik)
        robot_cfg = FR3Config()
        robot_cfg.controller = IKController.robotics_library
        robotics_library_tcp_offset = 0.185  # measured from flange to finger tip, automatically applied by the internal controller.
        robot_cfg.tcp_offset = rcsss.common.Pose(
            rcsss.common.FrankaHandTCPOffset()
        ) * rcsss.common.Pose(translation=[0, 0, robotics_library_tcp_offset])
        gripper_cfg = rcsss.hw.FHConfig()
        gripper = rcsss.hw.FrankaHand(ROBOT_IP, gripper_cfg)
        robot.set_parameters(robot_cfg)
        logger.info("Robot parameters set.")

        episodes = [
            "/home/ayad/ontouch/phantomtouch/phantomdata/handover_temp/dataset/e0/handover_collection_temp_e0.npz"
        ]
        # trajectories = np.load(trajectory_path)
        extrinsics = np.load(
            "/home/ayad/ontouch/calibration/data/orbbec/robotbase_camera_transform_orbbec_fr4.npy"
        )

        data = np.load(episodes[0])
        positions = moving_average(data["action"][:, :3], window_size=5)
        positions = data["action"][:, :3]
        rotations = data["action"][:, 3:6]
            # rotations = smooth_euler_rotations(data["action"][:, 3:6], window_size=5)
    #     rotations = R.from_quat(smooth_quaternions(
    #     R.from_euler('xyz', data["action"][:, 3:6]).as_quat(), window_size=5)
    # ).as_euler('xyz')

        # grips = moving_average(data["action"][:, 6], window_size=5)
        grips = data["action"][:, 6]
        # normalize grips to be between 0 and 1
        grips = (grips - np.min(grips)) / (np.max(grips) - np.min(grips))


        poses = []
        gripps = []
        for position, rotation, grip in zip(positions, rotations, grips):
            # add 10 cm to the z axis
            # position[2] += 0.02
            pose = rcsss.common.Pose(
                translation=np.reshape(position[:3], (3, 1)),
                rpy_vector=np.reshape(rotation[:3], (3, 1)),
            )
            poses.append(pose)
            gripps.append(grip)
        for pose,grip in zip(poses,grips):
            # robot.set_cartesian_position(pose)
            gripper.set_normalized_width(grip)

if __name__ == "__main__":
    main()
