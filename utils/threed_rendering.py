import sys
import cv2
import numpy as np
import open3d as o3d
from calibration.legacy.test_calibration_tools import (
    compute_fixed_extrinsics,
    compute_wrist_camera_extrinsics,
)
from utils.sim import compute_camera_matrices, get_camera_resolution

def point_cloud_info(pcd, logger,display=False):
    """Returns segregated arrays for each coordinate across all points in the point cloud."""
    points = np.asarray(pcd.points)
    xs = points[:, 0]
    ys = points[:, 1]
    zs = points[:, 2]
    
    if display:
        # show only points with z < 0.8
        # pcd = pcd.select_by_index(np.where(mask)[0])

        vis = o3d.visualization.Visualizer()
        vis.create_window()
        vis.add_geometry(pcd)
        # set up to be z and front x
        ctr = vis.get_view_control()
        ctr.set_up([0, 0, 1])
        ctr.set_front([1, 0, 0])

        vis.run()
        vis.destroy_window()
        logger.info("z min " + str(np.min(zs)))
        logger.info("x min " + str(np.min(xs)))
        logger.info("y min " + str(np.min(ys)))
        logger.info("z max " + str(np.max(zs)))
        logger.info("x max " + str(np.max(xs)))
        logger.info("y max " + str(np.max(ys)))

    return xs, ys, zs


def rgbd_to_pcd(intrinsics, resolution, im, dep_im, extrinsic, logger, display=False):
    """
    Convert RGB-D images to point cloud using given camera intrinsics and extrinsics.
    """
    phc = o3d.camera.PinholeCameraIntrinsic()
    fx, fy, cx, cy = (
        intrinsics[0, 0],
        intrinsics[1, 1],
        intrinsics[0, 2],
        intrinsics[1, 2],
    )
    width, height = resolution[0], resolution[1]
    phc.set_intrinsics(
        width=width,
        height=height,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
    )
    dep = o3d.geometry.Image(dep_im.astype(np.float32))
    if im is not None:
        im = o3d.geometry.Image((im).astype(np.uint8))
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            im, dep, convert_rgb_to_intensity=False, depth_scale=1.0
        )
        pcd = o3d.geometry.PointCloud.create_from_rgbd_image(
            rgbd,
            phc,
            extrinsic,
            project_valid_depth_only=True,
        )
    else:
        pcd = o3d.geometry.PointCloud.create_from_depth_image(
            dep, phc, extrinsic, project_valid_depth_only=True
        )
    point_cloud_info(pcd, logger, display)
    return pcd


def reconstruct_3d_from_observation(obs, env, camera_names, logger, display=False):
    """
    Perform 3D reconstruction from observation data.

    Parameters:
    obs (dict): Observation data containing depth and RGB frames.
    env_rel: Environment-related data to compute camera matrices.

    Returns:
    o3d.geometry.PointCloud: The reconstructed point cloud.
    """
    # Initialize point cloud
    pcd = o3d.geometry.PointCloud()
    for camera_name in camera_names:
        # Get camera information from the environment
        depth = obs["frames"][camera_name]["depth"]
        # log depth statistics
        logger.info(
            f"Depth statistics: min={np.min(depth)}, max={np.max(depth)}, mean={np.mean(depth)}"
        )
        rgb = obs["frames"][camera_name]["rgb"]

        # Compute camera matrices
        extrinsic_matrix, intrinsic_matrix = compute_camera_matrices(env, camera_name)

        # Perform 3D reconstruction
        pcd += rgbd_to_pcd(
            intrinsic_matrix,
            get_camera_resolution(env),
            rgb,
            depth,
            extrinsic_matrix,
            logger,
        )
    xs, ys, zs = point_cloud_info(pcd, logger, display)
    return pcd


def reconstruct_3d_hardware(
    cameras,
    cameras_dynamic_state,
    camera_set,
    logger,
    display=False,
    dynamic_poses=None,
    robot_to_world_poses=None,
):
    """
    Perform 3D reconstruction from observation data.

    Parameters:
    obs (dict): Observation data containing depth and RGB frames.
    env_rel: Environment-related data to compute camera matrices.

    Returns:
    o3d.geometry.PointCloud: The reconstructed point cloud.
    """
    try:
        assert (
            len(cameras_dynamic_state)
            == len(cameras)
        ), "Assertion failed: Lengths of cameras_dynamic_state, cameras do not match."
        assert (
            len(dynamic_poses) == len(robot_to_world_poses)
        ), "Assertion failed: Lengths of dynamic_poses and robot_to_world_poses do not match."
    except AssertionError as e:
            logger.error(f"Assertion failed: {e}\n"
                         f"Length of cameras_dynamic_state: {len(cameras_dynamic_state)}\n"
                         f"Length of cameras: {len(cameras)}\n"
                         f"Length of dynamic_poses: {len(dynamic_poses)}\n"
                         f"Length of robot_to_world_poses: {len(robot_to_world_poses)}")
            raise
    camera_set.start()
    camera_set.wait_for_frames()
    frameset = camera_set.get_latest_frames()
    intrisics_matrices = camera_set.get_device_intrinsics(cameras)[0]
    resolutions = camera_set.get_device_resolutions(cameras)
    # Initialize point cloud
    pcd = o3d.geometry.PointCloud()
    count_wrists = 1
    for i,(camera_name,camera_serial) in enumerate(cameras.items()):
        # Get camera information from the environment
        depth = frameset.frames[camera_name].camera.depth.data
        rgb = frameset.frames[camera_name].camera.color.data
        # log depth statistics
        logger.info(
            f"Depth statistics: min={np.min(depth)}, max={np.max(depth)}, mean={np.mean(depth)}, camera_name={camera_name}"
        )
        # Compute camera matrices
        intrinsic_matrix = intrisics_matrices[camera_name]["depth"]
        resolution = resolutions[camera_name]["depth"]
        dynamic_camera = cameras_dynamic_state[i]
        print(f"dynamic_camera: {dynamic_camera}")
        print(f"camera_name: {camera_name}")
        if dynamic_camera:
            camera_to_ee = compute_wrist_camera_extrinsics(camera_name,wrist_id=count_wrists)
            print(f"camera_to_ee: {camera_to_ee}", camera_name)
            sys.exit()
            ee_to_robot = dynamic_poses.popleft()
            robot_to_world = robot_to_world_poses.popleft()
            extrinsic_matrix = np.linalg.inv(
                robot_to_world @ ee_to_robot @ camera_to_ee
            )  # camera to world transformation
            count_wrists += 1
        else:
            extrinsic_matrix = compute_fixed_extrinsics(camera_name) # depends on robot pose measurement to aruco marker recordings
        # Perform 3D reconstruction
        pcd += rgbd_to_pcd(
            intrinsic_matrix,
            resolution,
            rgb,
            depth,
            extrinsic_matrix,
            logger,
        )
    xs, ys, zs = point_cloud_info(pcd, logger, display)
    return pcd
