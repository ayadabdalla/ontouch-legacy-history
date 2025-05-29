# load json file and analyze it
import json
import sys
import open3d as o3d
import os


def load_json(file_path):
    """Load a JSON file and return its content."""
    with open(file_path, 'r') as file:
        data = json.load(file)
    return data

# load cv2 depth image
def load_depth_image(file_path):
    """Load a depth image from a file."""
    import cv2
    depth_image = cv2.imread(file_path, cv2.IMREAD_UNCHANGED)
    return depth_image

# print the image statistics
# get the mean, min, max, and std of the image
import numpy as np
def image_statistics(image):
    """Calculate and return statistics of the image."""
    mean = np.mean(image)
    min_val = np.min(image)
    max_val = np.max(image)
    std_dev = np.std(image)
    return mean, min_val, max_val, std_dev

# show the image with pixel values
def show_image_with_pixel_values(image):
    """Display the image with pixel values."""
    import matplotlib.pyplot as plt
    plt.imshow(image, cmap='gray')
    plt.colorbar()
    plt.title('Depth Image with Pixel Values')
    plt.show()
# show_image_with_pixel_values(image)

# load cv2 color image
def load_color_image(file_path):
    """Load a color image from a file."""
    import cv2
    color_image = cv2.imread(file_path, cv2.IMREAD_COLOR)
    return color_image

# construct a pcd from the depth image and add the color to them
def depth_image_to_pcd(depth_image, color_image=None):
    """Convert a depth image to a point cloud."""
    import open3d as o3d
    h, w = depth_image.shape
    fx = fy = 525.0  # Focal length in pixels
    cx = w / 2.0
    cy = h / 2.0
    fx = 390.51531982421875
    fy = 390.0406188964844
    cx = 322.2947082519531
    cy = 241.6481475830078
    # Create a grid of pixel coordinates
    x, y = np.meshgrid(np.arange(w), np.arange(h))
    z = depth_image / 1000.0  # Convert depth from mm to meters

    # Compute the 3D coordinates
    x3d = (x - cx) * z / fx
    y3d = (y - cy) * z / fy

    points = np.stack((x3d.flatten(), y3d.flatten(), z.flatten()), axis=-1)
    
    if color_image is not None:
        colors = color_image.reshape(-1, 3) / 255.0  # Normalize colors
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        pcd.colors = o3d.utility.Vector3dVector(colors)
    else:
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)

    return pcd

# show the point cloud
# o3d.visualization.draw_geometries([pcd], window_name='Point Cloud from Depth Image')

# loop through a directory and load all the depth images and color images
def load_images_from_directory(depth_dir, color_dir):
    """Load all depth and color images from specified directories."""
    depth_images = []
    color_images = []
    # return paths of depth and color images
    depth_paths = []
    color_paths = []
    for filename in sorted(os.listdir(depth_dir)):
        if filename.endswith('.png'):
            depth_path = os.path.join(depth_dir, filename)
            color_path = os.path.join(color_dir, filename.replace('depth', 'rgb'))
            depth_image = load_depth_image(depth_path)
            color_image = load_color_image(color_path)
            depth_images.append(depth_image)
            color_images.append(color_image)
            depth_paths.append(depth_path)
            color_paths.append(color_path)
    return depth_images, color_images, depth_paths, color_paths


# Convert all depth images to point clouds and visualize them
def convert_images_to_point_clouds(depth_images, color_images=None):
    """Convert a list of depth images to point clouds."""
    pcds = []
    for i, depth_image in enumerate(depth_images):
        color_image = color_images[i] if color_images else None
        pcd = depth_image_to_pcd(depth_image, color_image=color_image)
        pcds.append(pcd)
        # transform the point cloud to the robot frame first to the hand and then to the robot
        pcd.transform(h_T_c)  # Assuming h_T_c is defined globally or passed as an argument
        # construct 4 * 4 transformation matrix from the robot_cartesian_poses
        translation = robot_cartesian_poses[i]['translation']
        rotation = robot_cartesian_poses[i]['rotation_matrix']
        transform = np.eye(4)
        transform[:3, :3] = rotation
        transform[:3, 3] = translation
        pcd.transform(transform)
        # # only zs that are less than 12 centimeters and greater than 0
        # points = np.asarray(pcd.points)
        # mask = (np.logical_and(points[:, 2] < 0.12, points[:, 2] > 0))
        # pcd.points = o3d.utility.Vector3dVector(points[mask])
        # colors = np.asarray(pcd.colors)
        # # only keep colors where z is less than 12 centimeters
        # pcd.colors = o3d.utility.Vector3dVector(colors[mask])
        # visualize the point cloud

    return pcds

# add all point clouds to a single point cloud
def combine_point_clouds(pcds):
    """Combine multiple point clouds into a single point cloud."""
    combined_pcd = o3d.geometry.PointCloud()
    for pcd in pcds:
        combined_pcd += pcd
    return combined_pcd

# Visualize the combined point cloud
def visualize_point_cloud(pcd):
    """Visualize a point cloud."""
    o3d.visualization.draw_geometries([pcd], window_name='Combined Point Cloud')

if __name__ == "__main__":

    global h_T_c, robot_cartesian_poses
    directory_path =f"/home/epon04yc/ontouch/playground/utn_cup/scan_20250529_201711"
    camera_in_hand_transform = "/home/epon04yc/ontouch/calibration/data/d405_hand_mounted/hand_camera_transform_d405_hand_mounted_fr4.npy"
    h_T_c = np.load(camera_in_hand_transform)
    print(h_T_c.shape)
    # get all json files in the directory
    json_files = []
    for root, _, files in os.walk(directory_path):
        json_files.extend([os.path.join(root, f) for f in files if f.endswith('.json') and f.startswith('metadata_')])
    print(f"Found {len(json_files)} JSON files in {root}")
    # sort the json files by name
    json_files.sort()
    json_data = []
    for json_file in json_files:
        json_path = os.path.join(directory_path, json_file)
        data = load_json(json_path)
        json_data.append(data)
    # print the number of json files loaded
    print(f"Loaded {len(json_files)} JSON files from {directory_path}")
    # convert the data["robot_cartesian_pose"] to numpy of shape (N, 4, 4)


    robot_cartesian_poses = []
    for data in json_data:
        if "robot_cartesian_pose" in data:
            robot_cartesian_poses.append(data["robot_cartesian_pose"])
    # convert to numpy array
    robot_cartesian_poses = np.array(robot_cartesian_poses)
    print(robot_cartesian_poses.shape)
    depth_dir = "/home/epon04yc/ontouch/playground/utn_cup/scan_20250529_201711/depth"
    color_dir = "/home/epon04yc/ontouch/playground/utn_cup/scan_20250529_201711/rgb"
    depth_images, color_images, depth_paths, color_paths = load_images_from_directory(depth_dir, color_dir)

    # load the depth and color images from the paths
    depth_images = [load_depth_image(path) for path in depth_paths]
    color_images = [load_color_image(path) for path in color_paths]
    print(f"Loaded {len(depth_images)} depth images and {len(color_images)} color images from the paths.")

    print(f"Loaded {len(depth_images)} depth images and {len(color_images)} color images.")
    pcds = convert_images_to_point_clouds(depth_images, color_images=color_images)
    combined_pcd = combine_point_clouds(pcds)

    visualize_point_cloud(combined_pcd)


