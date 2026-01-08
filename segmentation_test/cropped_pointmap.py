# import open3d as o3D
# import numpy as np

# point_cloud = o3D.io.read_point_cloud("/home/opid30up/ontouch/segmentation_test/point_cloud/output_pointcloud 252.ply")

# # pcd.points = o3D.utility.Vector3dVector(point_cloud)

# points = np.asarray(point_cloud.points)
# colors = np.asarray(point_cloud.colors)
# red = np.asarray([1,0,0])
# green = np.asarray([0,1,0])
# red_points = points[(points[:,2]<0.5)]
# green_points = points[(points[:,2]>0.5)]
# red_colors = np.tile(red, (len(red_points),1))
# green_colors = np.tile(red, (len(green_points),1))

# colors[(points[:,2]<0.5)] = red_colors
# colors[(points[:,2]>0.5)] = green_colors
# point_cloud.colors = o3D.utility.Vector3dVector(colors)
# # pcd.points = o3d.utility.Vector3dVector(valid_points)
# # point_cloud = point_cloud.select_by_index(np.where(points[:, 2]>0.8)[0], invert = False)

# o3D.visualization.draw_geometries([point_cloud])



import open3d as o3D
import numpy as np

point_cloud = o3D.io.read_point_cloud(
    "/home/opid30up/ontouch/segmentation_test/point_cloud/output_pointcloud 254.ply"
)

points = np.asarray(point_cloud.points)

z_max = 1.2  # meters
z_step = 0.01  # 1 cm

z_values = np.arange(0.0, z_max + z_step, z_step)

# Create points along Z axis
z_points = np.stack([
    np.zeros_like(z_values),  # x = 0
    np.zeros_like(z_values),  # y = 0
    z_values                  # z
], axis=1)

z_markers = o3D.geometry.PointCloud()
z_markers.points = o3D.utility.Vector3dVector(z_points)

z_markers.paint_uniform_color([1, 1, 0])


# Initialize colors if missing
if len(point_cloud.colors) == 0:
    colors = np.zeros_like(points)
else:
    colors = np.asarray(point_cloud.colors)

red   = np.array([1.0, 0.0, 0.0])
green = np.array([0.0, 1.0, 0.0])

# breakpoint()
low_mask  = points[:,2] <=0.770
high_mask = points[:,2] > 1.19

colors[low_mask]  = red
colors[high_mask] = green

point_cloud.colors = o3D.utility.Vector3dVector(colors)

# o3D.visualization.draw_geometries([point_cloud])
o3D.visualization.draw_geometries([z_markers, point_cloud])

point_cloud = point_cloud.select_by_index(np.where(points[:, 2]>0.8)[0], invert = False)

# o3D.visualization.draw_geometries([point_cloud])