import os
import cv2
import numpy as np

fx= 1124.38
fy= 1123.93
cx= 951.31
cy= 543.694

repository_directory = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
camera_name = "orbbec"
# load the previously saved transform
T = np.load(
    f"{repository_directory}/calibration/data/{camera_name}/robotbase_camera_transform_{camera_name}_fr4.npy",
    allow_pickle=True,
)
# create point cloud using the rgbd images in the folder
rgb = cv2.imread(
    "/home/ayad/ontouch/test_overlay/Color_1920x1080_275931471ms_e00000_00000.png",
)
# convert to rgb
rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
depth = np.load("/home/ayad/ontouch/test_overlay/extracted_RawDepth_275931472ms_e00000_00000.raw.npy",allow_pickle=False)
import open3d as o3d
#create o3d depth image
depth_image = o3d.geometry.Image(depth)
# create o3d rgb image
rgb_image = o3d.geometry.Image(rgb)
# create o3d rgbd image
rgbd_image = o3d.geometry.RGBDImage.create_from_color_and_depth(
    rgb_image, depth_image, convert_rgb_to_intensity=False
)
# create o3d point cloud
pcd = o3d.geometry.PointCloud.create_from_rgbd_image(
    rgbd_image,
    o3d.camera.PinholeCameraIntrinsic(
        width=1920,
        height=1080,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
    ),
)
# display the point cloud
# transform the point cloud to the robot base frame
pcd.transform(T)
# display the point cloud with the origin axes

# o3d.visualization.draw_geometries([pcd])
# paint points with x greater than 0.5 red and keep the rest with the original color
# pcd_new = o3d.geometry.PointCloud()
# points = np.asarray(pcd.points)
# colors = np.asarray(pcd.colors)
# colors[points[:, 0] > 0] = [0, 1, 0]
# colors[points[:, 0] <= 0] = [1, 0, 0]
# pcd_new.points = o3d.utility.Vector3dVector(points)
# pcd_new.colors = o3d.utility.Vector3dVector(colors) 
# o3d.visualization.draw_geometries([pcd_new])

# pcd_y = o3d.geometry.PointCloud()
# points_y = np.asarray(pcd.points)
# colors_y = np.asarray(pcd.colors)
# colors_y[points_y[:, 1] > 0] = [0, 1, 0]
# colors_y[points_y[:, 1] <= 0] = [1, 0, 0]
# pcd_y.points = o3d.utility.Vector3dVector(points_y)
# pcd_y.colors = o3d.utility.Vector3dVector(colors_y)
# # o3d.visualization.draw_geometries([pcd_y])

# pcd_z = o3d.geometry.PointCloud()
# points_z = np.asarray(pcd.points)
# colors_z = np.asarray(pcd.colors)
# colors_z[points_z[:, 2] > 0] = [0, 1, 0]
# colors_z[points_z[:, 2] <= 0] = [1, 0, 0]
# pcd_z.points = o3d.utility.Vector3dVector(points_z)
# pcd_z.colors = o3d.utility.Vector3dVector(colors_z)
# o3d.visualization.draw_geometries([pcd_z])

# add a point with translation [0.59,0.18,0.24] and rotation matrix

rotation_matrix = np.array([
    [-0.00617474, -0.999715, 0.023071],
    [0.0317128, -0.0232556, -0.999226],
    [0.999478, -0.00543832, 0.0318473]
])
translation = np.array([0.59, 0.18, 0.24])
# create a point cloud with the translation
pcd_translation = o3d.geometry.PointCloud()
pcd_translation.points = o3d.utility.Vector3dVector([translation])
pcd_translation.colors = o3d.utility.Vector3dVector([[1, 0, 0]])
# create a coordinate frame
coordinate_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1, origin=translation)

# visualize both
# o3d.visualization.draw_geometries([pcd_translation,pcd])
# add the coordinate frame to the point cloud
o3d.visualization.draw_geometries([pcd_translation, coordinate_frame,pcd])
# visualize the origin of the point cloud