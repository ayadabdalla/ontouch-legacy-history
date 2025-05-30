# Coordinate Transform Fix for Static Object Reconstruction
import json
import sys
import open3d as o3d
import os
import numpy as np
import cv2
import matplotlib.pyplot as plt


def load_json(file_path):
    """Load a JSON file and return its content."""
    with open(file_path, "r") as file:
        data = json.load(file)
    return data


def load_depth_image(file_path):
    """Load a depth image from a file."""
    # read from buffer using numpy
    depth_image = cv2.imread(file_path, cv2.IMREAD_ANYDEPTH)
    depth_image = depth_image / 10000.0  # Convert to meters
    return depth_image


def load_color_image(file_path):
    """Load a color image from a file."""
    color_image = cv2.imread(file_path, cv2.IMREAD_COLOR)
    color_image = cv2.cvtColor(color_image, cv2.COLOR_BGR2RGB)
    print(color_image.shape)
    return color_image


def load_mask_image(file_path):
    """Load a mask image from a file."""
    mask_image = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
    if mask_image is None:
        print(f"Warning: Mask image not found at {file_path}")
        return None
    return mask_image


def depth_image_to_pcd_camera_frame(
    depth_image,
    color_image=None,
    mask_image=None,
    camera_params=None,
    depth_range=(0.1, 2.0),
):
    """Convert depth image to point cloud in CAMERA coordinate frame."""
    h, w = depth_image.shape

    if camera_params is None:
        fx = 390.51531982421875
        fy = 390.0406188964844
        cx = 322.2947082519531
        cy = 241.6481475830078
    else:
        fx, fy, cx, cy = camera_params

    # Create pixel coordinate grids
    x, y = np.meshgrid(np.arange(w), np.arange(h))

    # Convert depth to meters and apply range filter
    z = depth_image
    # use mask if provided
    if mask_image is not None:
        mask = mask_image > 0
        z = np.where(mask, z, 0)
    else:
        mask = np.ones_like(z, dtype=bool)
    z = np.where((z > depth_range[0]) & (z < depth_range[1]), z, 0)
    valid_mask = (z > depth_range[0]) & (z < depth_range[1])

    # Compute 3D coordinates in CAMERA frame
    x3d = (x - cx) * z / fx
    y3d = (y - cy) * z / fy

    # Apply mask
    x3d_valid = x3d[valid_mask]
    y3d_valid = y3d[valid_mask]
    z_valid = z[valid_mask]

    points = np.stack((x3d_valid, y3d_valid, z_valid), axis=-1)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)

    if color_image is not None:
        colors_valid = color_image[valid_mask] / 255.0
        pcd.colors = o3d.utility.Vector3dVector(colors_valid)

    return pcd


def get_robot_to_camera_transform(robot_pose, camera_to_hand):
    """
    Get the transformation from robot coordinates to camera coordinates.

    The correct chain is: robot -> hand -> camera
    So: T_robot_to_camera = T_hand_to_camera @ T_hand_to_robot

    Since we're given:
    - robot_pose is T_hand_to_robot
    - camera_to_hand is T_camera_to_hand

    So we need:
    T_robot_to_camera = T_hand_to_camera @ T_hand_to_robot
                     = (T_camera_to_hand)^-1 @ T_hand_to_robot
    """
    # Extract robot to hand transform
    if isinstance(robot_pose, dict):
        T_hand_to_robot = np.eye(4)
        T_hand_to_robot[:3, :3] = np.array(robot_pose["rotation_matrix"])
        T_hand_to_robot[:3, 3] = np.array(robot_pose["translation"])
    else:
        T_hand_to_robot = robot_pose

    T_robot_to_hand = np.linalg.inv(T_hand_to_robot)

    # Get hand to camera transform (inverse of camera_to_hand)
    T_hand_to_camera = np.linalg.inv(camera_to_hand)

    # Compose transformations
    T_robot_to_camera = T_hand_to_camera @ T_robot_to_hand

    return T_robot_to_camera


def transform_pcd_to_robot_frame(pcd, robot_pose, camera_to_hand):
    """
    Transform point cloud from camera frame to robot frame.

    This is the INVERSE of the robot-to-camera transform.
    """
    # Get robot to camera transform
    T_robot_to_camera = get_robot_to_camera_transform(robot_pose, camera_to_hand)

    # We want camera to robot, so invert the transform
    T_camera_to_robot = np.linalg.inv(T_robot_to_camera)

    # Transform the point cloud
    pcd_robot = pcd.transform(T_camera_to_robot)

    return pcd_robot


def analyze_robot_poses(robot_poses):
    """Analyze robot poses to understand the scanning motion."""
    print("\n=== ANALYZING ROBOT POSES ===")

    positions = []
    orientations = []

    for i, pose in enumerate(robot_poses):
        if isinstance(pose, dict):
            translation = np.array(pose["translation"])
            rotation = np.array(pose["rotation_matrix"])
        else:
            translation = pose[:3, 3]
            rotation = pose[:3, :3]

        positions.append(translation)

        # Analyze orientation (robot's Z-axis direction)
        z_axis = rotation[:, 2]  # Third column is Z-axis direction
        orientations.append(z_axis)

        if i < 3:  # Show first few poses for debugging
            print(f"Pose {i}:")
            print(
                f"  Position: [{translation[0]:.3f}, {translation[1]:.3f}, {translation[2]:.3f}]"
            )
            print(
                f"  Z-axis direction: [{z_axis[0]:.3f}, {z_axis[1]:.3f}, {z_axis[2]:.3f}]"
            )

    positions = np.array(positions)
    orientations = np.array(orientations)

    # Calculate center of robot positions (approximate object location)
    center = np.mean(positions, axis=0)
    radius = np.mean(np.linalg.norm(positions - center, axis=1))

    print(f"Robot motion center: [{center[0]:.3f}, {center[1]:.3f}, {center[2]:.3f}]")
    print(f"Average radius: {radius:.3f}m")

    # Check if orientations point toward center (good scanning pattern)
    center_directions = center - positions
    center_directions = center_directions / np.linalg.norm(
        center_directions, axis=1, keepdims=True
    )

    # Compare with robot orientations
    alignment = np.sum(orientations * center_directions, axis=1)
    avg_alignment = np.mean(alignment)
    print(
        f"Average orientation alignment with center: {avg_alignment:.3f} (1.0 = perfect)"
    )

    return center, radius


def visualize_coordinate_frames(robot_poses, camera_to_hand, show_every_n=4):
    """Visualize coordinate frames to debug transformations."""
    print("\n=== VISUALIZING COORDINATE FRAMES ===")

    geometries = []

    # robot coordinate frame (origin)
    robot_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.2)
    geometries.append(robot_frame)

    for i in range(0, len(robot_poses), show_every_n):
        pose = robot_poses[i]

        # Robot hand frame
        if isinstance(pose, dict):
            translation = np.array(pose["translation"])
            rotation = np.array(pose["rotation_matrix"])
        else:
            translation = pose[:3, 3]
            rotation = pose[:3, :3]

        hand_transform = np.eye(4)
        hand_transform[:3, :3] = rotation
        hand_transform[:3, 3] = translation

        hand_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1)
        hand_frame.transform(hand_transform)
        geometries.append(hand_frame)

        # Camera frame
        camera_transform = hand_transform @ camera_to_hand
        camera_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.05)
        camera_frame.transform(camera_transform)
        geometries.append(camera_frame)

    print(f"Showing coordinate frames for every {show_every_n}th pose")
    print("Red=X, Green=Y, Blue=Z")
    print("Large frame=robot, Medium=Hand, Small=Camera")

    o3d.visualization.draw_geometries(
        geometries, window_name="Coordinate Frames", width=1200, height=800
    )


def analyze_single_pcd(pcd, frame_size=0.1, title="Single PCD Analysis"):
    """
    Visualize a single point cloud with a coordinate frame to check axes alignment.
    """
    if not isinstance(pcd, o3d.geometry.PointCloud):
        print("Error: Provided object is not a point cloud.")
        return

    print(f"Point cloud has {len(pcd.points)} points.")

    # Coordinate frame at origin
    coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=frame_size)

    # Visualize
    o3d.visualization.draw_geometries(
        [pcd, coord_frame], window_name=title, width=1200, height=800
    )


def process_static_object_reconstruction(
    directory_path, camera_transform_path, reference_frame="robot", voxel_size=0.005
):
    """
    Process point clouds for static object reconstruction.

    Args:
        reference_frame: frame name
    """
    print("=== STATIC OBJECT RECONSTRUCTION ===")
    print(f"Reference frame: {reference_frame}")

    # Load camera-to-hand transform
    h_T_c = np.load(camera_transform_path)
    print(f"camera-to-hand transform loaded: {h_T_c.shape}")
    print("camera-to-hand transform:")
    print(h_T_c)

    # Load JSON metadata
    json_files = []
    for root, _, files in os.walk(directory_path):
        json_files.extend(
            [
                os.path.join(root, f)
                for f in files
                if f.endswith(".json") and f.startswith("metadata_")
            ]
        )
    json_files.sort()

    json_data = [load_json(f) for f in json_files]
    robot_poses = [
        data["robot_cartesian_pose"]
        for data in json_data
        if "robot_cartesian_pose" in data
    ]

    print(f"Loaded {len(robot_poses)} robot poses")

    # Analyze robot poses
    object_center, scan_radius = analyze_robot_poses(robot_poses)

    # Visualize coordinate frames for debugging
    response = input("Visualize coordinate frames for debugging? (y/n): ")
    if response.lower() == "y":
        visualize_coordinate_frames(robot_poses, h_T_c)

    # Load and process images
    depth_dir = os.path.join(directory_path, "depth")
    color_dir = os.path.join(directory_path, "rgb")

    depth_files = sorted([f for f in os.listdir(depth_dir) if f.endswith(".png")])
    print(f"Processing {len(depth_files)} image pairs...")

    # Process each viewpoint
    pcds_robot = []

    for i, filename in enumerate(depth_files):
        if i >= len(robot_poses):
            break

        depth_path = os.path.join(depth_dir, filename)
        color_path = os.path.join(color_dir, filename.replace("depth", "rgb"))
        mask_path = os.path.join(
            depth_dir.replace("depth", "sam2-vid_output"), filename.replace("depth", "mask_rgb")
        )

        if not os.path.exists(color_path):
            print(f"Warning: Color image not found for {filename}")
            continue

        # Load images
        depth_image = load_depth_image(depth_path)
        color_image = load_color_image(color_path)
        mask_image = load_mask_image(mask_path)

        if depth_image is None or color_image is None:
            print(f"Warning: Failed to load images for {filename}")
            continue

        # Convert to point cloud in camera frame
        pcd_camera = depth_image_to_pcd_camera_frame(
            depth_image, color_image, mask_image, depth_range=(0.07, 0.5)
        )

        if len(pcd_camera.points) == 0:
            print(f"Warning: Empty point cloud for image {i}")
            continue

        # Transform to robot frame
        pcd_robot = transform_pcd_to_robot_frame(pcd_camera, robot_poses[i], h_T_c)
        pcds_robot.append(pcd_robot)

        if (i + 1) % 8 == 0:
            print(f"Processed {i + 1}/{len(depth_files)} images")

    print(f"Successfully processed {len(pcds_robot)} point clouds")

    if len(pcds_robot) == 0:
        print("ERROR: No valid point clouds generated!")
        return None, None

    # Combine all point clouds
    print("\n=== COMBINING POINT CLOUDS ===")
    combined_pcd = o3d.geometry.PointCloud()
    for pcd in pcds_robot:
        combined_pcd += pcd

    print(f"Combined point cloud: {len(combined_pcd.points)} points")

    # Apply voxel filtering to reduce redundancy
    # if voxel_size > 0:
    #     print(f"Applying voxel filtering with size {voxel_size}m...")
    #     original_size = len(combined_pcd.points)
    #     combined_pcd = combined_pcd.voxel_down_sample(voxel_size=voxel_size)
    #     print(f"Reduced from {original_size} to {len(combined_pcd.points)} points")

    # Remove statistical outliers
    # print("Removing statistical outliers...")
    # combined_pcd, outlier_indices = combined_pcd.remove_statistical_outlier(
    #     nb_neighbors=20, std_ratio=2.0)
    # print(f"Removed {len(outlier_indices)} outlier points")

    # Final result
    print(f"\n=== FINAL RESULT ===")
    print(f"Final point cloud: {len(combined_pcd.points)} points")

    # Visualize with coordinate frame
    coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1)

    o3d.visualization.draw_geometries(
        [combined_pcd, coord_frame],
        window_name=f"Static Object - {reference_frame} frame",
        width=1200,
        height=800,
    )

    return combined_pcd, pcds_robot


if __name__ == "__main__":
    # Configuration
    directory_path = "/home/epon04yc/ontouch/playground/utn_cup/scan_20250529_201711"
    camera_transform_path = "/home/epon04yc/ontouch/calibration/data/d405_hand_mounted/hand_T_camera_transform_d405_hand_mounted_fr4.npy"

    reference_frame = "robot_base"

    combined_pcd, individual_pcds = process_static_object_reconstruction(
        directory_path,
        camera_transform_path,
        reference_frame=reference_frame,
        voxel_size=0.0005,
    )

    analyze_single_pcd(individual_pcds[0], frame_size=0.1)
