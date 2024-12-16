# Import standard libraries
import time
import numpy as np
import sys

from rcsss._core.common import RPY

# Import repo modules
from calibration.calibration_utils import (
    FIXED_ROBOT_ORN,
    ROBOT_IP,
    WORLD_to_ROBOTONE,
    eulertoquat,
    generate_step_orientation,
    generate_step_pos,
    inverse_transform,
    pos_orn_to_matrix,
    wait_until_stable_joint_velocities,
)

# Import rcsss modules
import rcsss
from rcsss._core.hw import FR3Config, IKController
from rcsss.control.fr3_desk import FCI, Desk
from rcsss.control.utils import load_creds_fr3_desk
from rcsss.envs.factories import default_realsense, get_urdf_path

# constants
POSE_IN_WORLD = [0, 0, 0.2, 1]
user, pw = load_creds_fr3_desk()

if __name__ == "__main__":
    single = False
    # initialize devices
    resource_manger = FCI(Desk(ROBOT_IP, user, pw), unlock=True, lock_when_done=False)
    with resource_manger:
        urdf_path = get_urdf_path(
            None, allow_none_if_not_found=False
        )  # get urdf from site packages if not provided
        print(urdf_path)
        ik = rcsss.common.IK(
            urdf_path
        )  # TODO: necessary to imitialize so for data types
        robot = rcsss.hw.FR3(ROBOT_IP, ik)
        robot_cfg = FR3Config()
        robot_cfg.controller = IKController.robotics_library
        robot_cfg.tcp_offset = rcsss.common.Pose(
            rcsss.common.FrankaHandTCPOffset()
        ) * rcsss.common.Pose(translation=[0, 0, 0.068])
        robot.set_parameters(robot_cfg)
        all_cameras = {
            "wrist-one": "244222071045",
        }
        # camera_set = default_realsense(all_cameras)
        # camera_set.start()
        # camera_set.wait_for_frames()

        # get initial robot pose
        start_pos = robot.get_cartesian_position().pose_matrix()[:3, 3]
        start_rot = robot.get_cartesian_position().pose_matrix()[:3, :3]
        print(f"start_pos: {start_pos}")
        print(f"start_rot: {start_rot}")

        i = 0
        transforms = []
        if not single:
            orns = generate_step_orientation(roll=np.pi, tilt_angle=np.pi / 4, step=0.02)
            poses = generate_step_pos(
                POSE_IN_WORLD,
                r=0.05,
                pos_initial_angle=0,
                orientation_steps=len(orns),
                pos_angular_step=0.04,
                pos_translation_step=0.02,
            )
            views_in_world = zip(poses, orns)
        else:
            views_in_world = zip([[0, 0, 0.1, 1]], [FIXED_ROBOT_ORN])
        for pose_in_world, orn in views_in_world:
            pose_in_robot = WORLD_to_ROBOTONE.dot(pose_in_world)
            try:
                robot.set_cartesian_position(
                    rcsss.common.Pose(
                        translation=pose_in_robot[:3],
                        quaternion=eulertoquat(orn),
                    )
                )
                wait_until_stable_joint_velocities(robot)
                # sys.exit()
            # except rcsss.common.LibFrankaException as e:
            #     print(f"LibFrankaException occurred: {e}")
            #     print("Attempting to recover...")
            #     robot.automatic_error_recovery()
            except Exception as e:
                print(f"An unexpected error occurred: {e}")
                robot.automatic_error_recovery()
    #         if (
    #             np.linalg.norm(
    #                 robot.get_cartesian_position().pose_matrix()[:3, 3] - world_pose_in_robot[:3], 2
    #             )
    #             > 0.01
    #         ):
    #             print("failed to get view, pos error is: ")
    #             print(
    #                 np.linalg.norm(
    #                     robot.get_cartesian_position().pose_matrix()[:3, 3] - world_pose_in_robot[:3], 2
    #                 )
    #             )
    #             continue
    #         else:
    #             print("got view within the following tolerance: ")
    #             print(
    #                 np.linalg.norm(
    #                     robot.get_cartesian_position().pose_matrix()[:3, 3] - world_pose_in_robot[:3], 2
    #                 )
    #             )
    #             pass
    #     #

    #     # ###############################transforms calculator from scene###########################################
    #     frame_util = FrameUtil(
    #         robot, camera
    #     )  # here you initialized a camera program thread
    #     frame_util.start()
    #     rgb, dep = frame_util.camera.get_image()  # here you get the latest image
    #     # show current image
    #     # cv2.imshow("image",rgb[:, :, ::-1])
    #     # cv2.imshow("depth",dep)
    #     # cv2.waitKey(0)

    #     # ####################wait for transforms to be calculated###############################################
    #     while frame_util._T_camera_in_socket is None:
    #         print("transform is none")
    #         continue
    #     print("transform calculated")
    #     time.sleep(0.1)
    #     T_tcp_in_robot = robot.get_tcp_pose()
    #     T_wcamera_in_tcp = inverse_transform(T_tcp_in_robot).dot(
    #         WORLD_IN_ROBOT.dot(frame_util._T_camera_in_socket)
    #     )
    #     # #####################################################################################################

    #     # ########Save transform###############
    #     frame_util.stop()
    #     frame_util.wait()
    #     transforms.append(T_wcamera_in_tcp)
    #     print(f"transform {i} recorded")
    #     i = i + 1
    #     # #####################################
    # transforms = np.mean(transforms, axis=0)
    # np.save(
    #     f"{cfg.save_directory}/wcamera_tcp_transform", transforms, allow_pickle=True
    # )
    # print("saved_transform")
