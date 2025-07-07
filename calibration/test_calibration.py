import os
import cv2
import numpy as np

from calibration.kalibr_detector import RealSenseCamera

# fx= 1124.38
# fy= 1123.93
# cx= 951.31
# cy= 543.694

cx= 324.75
cy= 244.7
fx= 606.77
fy= 607

repository_directory = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# camera_name = "orbbec"
# # load the previously saved transform
# T = np.load(
#     f"{repository_directory}/calibration/data/{camera_name}/robotbase_camera_transform_{camera_name}_fr4.npy",
#     allow_pickle=True,
# )
# # create point cloud using the rgbd images in the folder
# rgb = cv2.imread(
#     "/home/ayad/ontouch/test_overlay/Color_1920x1080_275931471ms_e00000_00000.png",
# )
# # convert to rgb
# rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
# depth = np.load("/home/ayad/ontouch/test_overlay/extracted_RawDepth_275931472ms_e00000_00000.raw.npy",allow_pickle=False)

T =np.load(f"{repository_directory}/calibration/data/realsense_opposite/robotbase_camera_transform_realsense_opposite_fr4.npy", allow_pickle=True)
rs_camera = RealSenseCamera()
rs_camera.initialize_stream("244222071045")
rgb, depth, scale = rs_camera.get_aligned_rgbd()
intrinsics = rs_camera.get_intrinsics()
print(intrinsics)
# print(fx, fy, cx, cy)
# cv2.imshow("rgb", rgb)
# cv2.imshow("depth", depth)
# cv2.waitKey(0)

import open3d as o3d
#create o3d depth image
depth_image = o3d.geometry.Image(depth)
# create o3d rgb image
# convert to c style rgb
rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
rgb = rgb.astype(np.uint8)
# create o3d image
rgb_image = o3d.geometry.Image(rgb)
# create o3d rgbd image
rgbd_image = o3d.geometry.RGBDImage.create_from_color_and_depth(
    rgb_image, depth_image, convert_rgb_to_intensity=False
)
# create o3d point cloud
pcd = o3d.geometry.PointCloud.create_from_rgbd_image(
    rgbd_image,
    o3d.camera.PinholeCameraIntrinsic(
        width=640,
        height=480,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
    ),
)
# display the point cloud
# transform the point cloud to the robot base frame
pcd.transform(T)

# add a point with translation [0.59,0.18,0.24] and rotation matrix

# rotation_matrix = np.array([
#     [-0.00617474, -0.999715, 0.023071],
#     [0.0317128, -0.0232556, -0.999226],
#     [0.999478, -0.00543832, 0.0318473]
# ])
rotation_matrix = np.eye(3)  # Use identity matrix for no rotation
translation = np.array([0, 0, 0])
# create a point cloud with the translation
pcd_translation = o3d.geometry.PointCloud()
pcd_translation.points = o3d.utility.Vector3dVector([translation])
pcd_translation.colors = o3d.utility.Vector3dVector([[1, 0, 0]])

pcd_translation= pcd_translation.transform(T)
# create a coordinate frame
coordinate_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1, origin=translation)

# visualize both
# o3d.visualization.draw_geometries([pcd_translation,pcd])
# add the coordinate frame to the point cloud
o3d.visualization.draw_geometries([pcd_translation, coordinate_frame,pcd])
# visualize the origin of the point cloud