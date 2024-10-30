import cv2
import numpy as np
import open3d as o3d
from calibration.calibrate_extrinsics import compute_fixed_extrinsics, compute_wrist_camera_extrinsics
from utils.camera import compute_camera_matrices, get_camera_resolution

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
        logger.info(f"Depth statistics: min={np.min(depth)}, max={np.max(depth)}, mean={np.mean(depth)}")
        rgb = obs["frames"][camera_name]["rgb"]

        # Compute camera matrices
        extrinsic_matrix, intrinsic_matrix = compute_camera_matrices(env, camera_name)
        
        # Perform 3D reconstruction
        pcd+= rgbd_to_pcd(intrinsic_matrix, get_camera_resolution(env), rgb, depth, extrinsic_matrix, logger)
    xs,ys,zs = point_cloud_info(pcd, logger, display)
    return pcd

def reconstruct_3d_hardware(cameras,camera_set, logger, display=False, pose=None):
    """
    Perform 3D reconstruction from observation data.
    
    Parameters:
    obs (dict): Observation data containing depth and RGB frames.
    env_rel: Environment-related data to compute camera matrices.
    
    Returns:
    o3d.geometry.PointCloud: The reconstructed point cloud.
    """
    frameset = camera_set.get_latest_frames()
    intrisics_matrices=camera_set.get_device_intrinsics(cameras)
    resolutions=camera_set.get_device_resolutions(cameras)
    # Initialize point cloud
    pcd = o3d.geometry.PointCloud()
    for camera_name in cameras.keys():
        # Get camera information from the environment
        depth = frameset.frames[camera_name].camera.depth.data
        # # show the depth image using cv2
        # cv2.imshow('depth',depth)
        # # show values on hover
        # cv2.setMouseCallback('depth', show_values)
        # # define show_values function
        # def show_values(event, x, y, flags, param):
        #     if event == cv2.EVENT_LBUTTONDBLCLK:
        #         print(depth[y,x])
        # cv2.waitKey()

        # log depth statistics
        logger.info(f"Depth statistics: min={np.min(depth)}, max={np.max(depth)}, mean={np.mean(depth)}")
        rgb = frameset.frames[camera_name].camera.color.data

        # Compute camera matrices
        intrinsic_matrix = intrisics_matrices[camera_name]['depth']
        # extrinsic_matrix = compute_fixed_extrinsics(camera_name)
        if True: #TODO: change to a flag indicating wrist camera
            camera_to_ee = compute_wrist_camera_extrinsics(camera_name)
            ee_to_robot = pose
            extrinsic_matrix = np.linalg.inv(ee_to_robot @ camera_to_ee) # camera to robot base transformation
        # extrinsic_matrix, intrinsic_matrix = compute_camera_matrices(env, camera_name)
        
        # Perform 3D reconstruction
        pcd+= rgbd_to_pcd(intrinsic_matrix, resolutions[camera_name]['depth'], rgb, depth, extrinsic_matrix, logger)
    xs,ys,zs = point_cloud_info(pcd, logger, display)
    return pcd
