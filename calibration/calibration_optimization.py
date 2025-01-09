# Import standard libraries
import logging
import os
import sys
import time
import cv2
import numpy as np

# Import repo modules
from calibration.aruco_detector import ArucoDetector
from utils.robot import (
    FIXED_ROBOT_ORN,
    ROBOT_IP,
    WORLD_to_ROBOTONE,
    WORLD_to_ROBOTTWO,
    generate_step_orientation,
    generate_step_pos,
    wait_until_stable_joint_velocities,
)
from utils.transformations import eulertoquat

# Import rcsss modules
import rcsss
from rcsss._core.hw import FR3Config, IKController
from rcsss.control.fr3_desk import FCI, Desk
from rcsss.control.utils import load_creds_fr3_desk
from rcsss.envs.factories import default_realsense, get_urdf_path

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)
logger.addHandler(logging.StreamHandler())

# constants
POSE_IN_WORLD = [0, 0, 0.35, 1]
user, pw = load_creds_fr3_desk()

if __name__ == "__main__":
    single = False
    camera_name = "wrist-two"
    # initialize devices
    resource_manger = FCI(Desk(ROBOT_IP, user, pw), unlock=True, lock_when_done=False)
    with resource_manger:
        urdf_path = get_urdf_path(
            urdf_path=None, allow_none_if_not_found=False
        )  # get urdf from site packages directory if not provided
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
        camera_dict = {
            "wrist-two": "243522070385",
        }
        camera_set = default_realsense(camera_dict)
        camera_set.start()
        camera_set.wait_for_frames()

        # get initial robot pose
        start_pos = robot.get_cartesian_position().pose_matrix()[:3, 3]
        start_rot = robot.get_cartesian_position().pose_matrix()[:3, :3]
        print(f"start_pos: {start_pos}")
        print(f"start_rot: {start_rot}")

        i = 0
        transforms = []
        if not single:
            orns = generate_step_orientation(
                roll=np.pi, tilt_angle=np.pi / 4, angular_step=0.005
            )
            poses = generate_step_pos(
                POSE_IN_WORLD, r=0.05, pos_initial_angle=0, steps_nu=len(orns)
            )
            views_in_world = zip(poses, orns)
        else:
            # single shot optimization
            views_in_world = zip([[0, 0, 0.35, 1]], [FIXED_ROBOT_ORN])
        for pose_in_world, orn in views_in_world:
            pose_in_robot = WORLD_to_ROBOTTWO.dot(pose_in_world)
            print(f"pose_in_robot: {pose_in_robot}")
            print(f"orn: {orn}")
            try:
                robot.set_cartesian_position(
                    rcsss.common.Pose(
                        translation=pose_in_robot[:3],
                        quaternion=eulertoquat(orn[:3]),
                    )
                )
                # wait_until_stable_joint_velocities(robot)
                # sys.exit()
            except Exception as e:
                print(f"An unexpected error occurred: {e}")
                robot.automatic_error_recovery()
            # if orn[3] == 4:
            #     # break in the fourth quadrant
            #     break
            frameset = camera_set.get_latest_frames()
            depth = frameset.frames["wrist-two"].camera.depth.data
            color = frameset.frames["wrist-two"].camera.color.data

            def mouse_callback(event, x, y, flags, param):
                # destroy the window color first
                if event == cv2.EVENT_MOUSEMOVE:
                    depth_value = depth[y, x]
                    color_copy = color.copy()
                    cv2.putText(
                        color_copy,
                        f"Depth: {depth_value:.2f}",
                        (x, y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 0),
                        1,
                        cv2.LINE_AA,
                    )
                    cv2.imshow("color", color_copy)
                    cv2.waitKey(0.1)
                    cv2.destroyWindow("color")

            cv2.imshow("depth", depth)
            cv2.setMouseCallback("depth", mouse_callback)
            # if cv2.waitKey(1) != -1:
            #     break
            cv2.waitKey(0)
            for i, camera_name in enumerate(camera_dict.keys()):
                for marker_id in range(1, 7):
                    camera_set.wait_for_frames()  # wait for frames to be available
                    marker_detector = ArucoDetector(
                        camera_set=camera_set,
                        marker_size=0.06,
                        marker_dict="aruco.DICT_4X4_250",
                        marker_id=marker_id,
                        camera_dict=camera_dict,
                        camera_name=camera_name,
                        visualize=True,
                    )  # create an instance of the aruco detector
                    pose = marker_detector.estimate_pose()  # estimate pose of the marker
                    if pose is not None:
                        logger.info(f"pose of {camera_name} is {pose}")
                        logger.info(f"inverse pose of {camera_name} is {np.linalg.inv(pose)}")
                        repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                        file = open(
                            f"{repo_dir}/calibration/marker_pose_{camera_name}_{marker_id}.txt", "w"
                        )
                        file.write(str(pose))
                        file.close()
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
