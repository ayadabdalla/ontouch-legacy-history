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


def filter_trajectories(trajectories):
    # do exponential average on only the z axis
    filtered_positions = []
    filtered_normals = []
    filtered_thumbs = []
    for trajectory in trajectories:
        data = np.load(trajectory)
        positions = data["positions"]
        normals = data["normals"]
        thumbs = data["thumb_vectors"]
        filtered_z = np.zeros_like(positions[:, 2])
        # expect the next 2 steps and compare to the actual and if it's too far ignore it
        indeces = []
        for i in range(0, len(positions) - 2):
            filtered_z[i] = 0.8 * positions[i + 2, 2] + 0.2 * positions[i + 1, 2]
            # Check if the current z is too far from the expected z
            if abs(positions[i, 2] - filtered_z[i]) > 0.1:
                # store index of the filtered z
                indeces.append(i)
        positions = np.delete(positions, indeces, axis=0)
        normals = np.delete(normals, indeces, axis=0)
        thumbs = np.delete(thumbs, indeces, axis=0)
        print(f"Filtered out: {len(indeces)}")
        filtered_positions.append(positions)
        filtered_thumbs.append(thumbs)
        filtered_normals.append(normals)
    return filtered_positions, filtered_normals, filtered_thumbs


def normal_up_to_quaternion(normal, up=None, eps=1e-6):
    # Normalize the input normal vector
    normal = -normal / np.linalg.norm(normal, 2)

    # Set the z-axis as the provided normal vector
    basis_three = up

    # Calculate a perpendicular vector to the z-axis for the x-axis
    # basis_one = np.cross(np.array([0, 0, 1]), basis_three)
    basis_one = normal
    basis_one = basis_one / np.linalg.norm(basis_one, 2)

    # if basis one is zero vector use x-axis
    if np.linalg.norm(basis_one, 2) == 0:
        print("basis one is zero vector")
        basis_one = np.array([1, 0, 0])

    # Calculate the y-axis as the cross product of the z-axis and x-axis
    basis_two = np.cross(basis_three, basis_one)
    basis_two = basis_two / np.linalg.norm(basis_two, 2)

    # Construct the rotation matrix
    rot = np.vstack((basis_one, basis_two, basis_three)).T
    return rot

    # # Calculate the quaternion from the rotation matrix using scipy
    # r = R.from_matrix(rot)
    # quat = r.as_quat(scalar_first=True)  # Convert rotation matrix to quaternion
    # # Check if the quaternion is negative
    # if quat[0] < 0:
    #     quat = -quat
    #     print("quaternion is negative")
    # else:
    #     print("quaternion is already positive")
    return rot  # Ensure unit quaternion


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
        robot.set_parameters(robot_cfg)
        logger.info("Robot parameters set.")
        # define a starting pose for the handover
        # rotation_matrix = np.array(
        #     [
        #         [0.062494, 0.995003, 0.0778738],
        #         [0.0662755, 0.0737168, -0.995075],
        #         [-0.995842, 0.0673473, -0.0613374],
        #     ]
        # )
        rotation_matrix = np.array([
            [0.0166574, 0.999784, 0.0124351],
            [0.124451, 0.010267, -0.992173],
            [-0.992086, 0.0180745, -0.124253]
        ])
        # rotation_matrix = np.array([
        #     [-0.00617474, -0.999715, 0.023071],
        #     [0.0317128, -0.0232556, -0.999226],
        #     [0.999478, -0.00543832, 0.0318473]
        # ])
        nice_orn = R.from_matrix(rotation_matrix)
        nice_quat = nice_orn.as_quat(
            scalar_first=True
        )  # Convert rotation matrix to quaternion

        # handover_pose = rcsss.common.Pose(translation=[0.59,0.18,0.24], rotation=rotation_matrix) #absolute pose for robot ee looking down, camera forward
        # robot.set_cartesian_position(handover_pose)

        trajectories = [
            "/home/ayad/ontouch/phantomtouch/phantomdata/trajectories/e0/hand_keypoints_e0_right.npz",
            "/home/ayad/ontouch/phantomtouch/phantomdata/trajectories/e1/hand_keypoints_e1_right.npz",
            "/home/ayad/ontouch/phantomtouch/phantomdata/trajectories/e2/hand_keypoints_e2_right.npz",
            "/home/ayad/ontouch/phantomtouch/phantomdata/trajectories/e3/hand_keypoints_e3_right.npz",
            "/home/ayad/ontouch/phantomtouch/phantomdata/trajectories/e4/hand_keypoints_e4_right.npz",
            "/home/ayad/ontouch/phantomtouch/phantomdata/trajectories/e5/hand_keypoints_e5_right.npz",
            "/home/ayad/ontouch/phantomtouch/phantomdata/trajectories/e6/hand_keypoints_e6_right.npz",
            "/home/ayad/ontouch/phantomtouch/phantomdata/trajectories/e7/hand_keypoints_e7_right.npz",
            "/home/ayad/ontouch/phantomtouch/phantomdata/trajectories/e8/hand_keypoints_e8_right.npz",
            "/home/ayad/ontouch/phantomtouch/phantomdata/trajectories/e9/hand_keypoints_e9_right.npz",
            "/home/ayad/ontouch/phantomtouch/phantomdata/trajectories/e10/hand_keypoints_e10_right.npz",
            "/home/ayad/ontouch/phantomtouch/phantomdata/trajectories/e11/hand_keypoints_e11_right.npz",
            "/home/ayad/ontouch/phantomtouch/phantomdata/trajectories/e12/hand_keypoints_e12_right.npz",
            "/home/ayad/ontouch/phantomtouch/phantomdata/trajectories/e13/hand_keypoints_e13_right.npz",
            "/home/ayad/ontouch/phantomtouch/phantomdata/trajectories/e14/hand_keypoints_e14_right.npz",
        ]
        # trajectories = np.load(trajectory_path)
        extrinsics = np.load(
            "/home/ayad/ontouch/calibration/data/orbbec/robotbase_camera_transform_orbbec_fr4.npy"
        )
        # filter trajectories
        positions, rotations, thumbs = filter_trajectories(trajectories)
        # convert positions to robot base frame
        positions = positions[9]
        rotations = rotations[9]
        thumbs = thumbs[9]

        positions = np.concatenate(
            [positions, np.ones((positions.shape[0], 1))], axis=1
        )
        positions = np.dot(extrinsics, positions.T).T

        rotations = np.concatenate(
            [rotations, np.zeros((rotations.shape[0], 1))], axis=1
        )
        rotations = np.dot(extrinsics, rotations.T).T
        rotations = rotations[:, :3]

        thumbs = np.concatenate([thumbs, np.zeros((thumbs.shape[0], 1))], axis=1)
        thumbs = np.dot(extrinsics, thumbs.T).T
        thumbs = thumbs[:, :3]

        rotation_matrices = []
        for i in range(rotations.shape[0]):
            normal = rotations[i]
            thumb = thumbs[i]
            rotation_matrix = normal_up_to_quaternion(normal, thumb)
            rotation_matrices.append(rotation_matrix)
        for position, rotation_matrix in zip(positions, rotation_matrices):
            ############## set the robot to the position and orientation
            # add 10 cm to the z axis
            position[2] += 0.05
            pose = rcsss.common.Pose(
                translation=np.reshape(position[:3], (3, 1)),
                rotation=rotation_matrix
            )
            robot.set_cartesian_position(pose)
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
