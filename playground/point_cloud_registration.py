import open3d as o3d
import numpy as np

# Load two meshes
source_mesh = o3d.io.read_triangle_mesh("/home/epon04yc/InstantMesh/outputs/instant-mesh-large/cake/meshes/alpha_00130.obj") # TODO: use cfg file
target_mesh = o3d.io.read_triangle_mesh("/home/epon04yc/InstantMesh/outputs/instant-mesh-large/cake/meshes/alpha_0000.obj") # TODO: use cfg file

# Convert meshes to point clouds
source_pcd = source_mesh.sample_points_uniformly(number_of_points=1000)
target_pcd = target_mesh.sample_points_uniformly(number_of_points=1000)

# before centering
o3d.visualization.draw_geometries([source_pcd, target_pcd], window_name="Before Centering")

# Center the point clouds before registration
print("Centering point clouds...")
source_center = source_pcd.get_center()
target_center = target_pcd.get_center()

print(f"Source center: {source_center}")
print(f"Target center: {target_center}")

# Translate both point clouds to origin
source_pcd.translate(-source_center)
target_pcd.translate(-target_center)

# Verify centering
print(f"Source center after centering: {source_pcd.get_center()}")
print(f"Target center after centering: {target_pcd.get_center()}")

# Optionally, you can estimate normals for better registration results
source_pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30))
target_pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30))

# Visualize the centered point clouds
o3d.visualization.draw_geometries([source_pcd, target_pcd], window_name="After Centering, Before Registration")

# Apply point-to-point ICP registration
threshold = 0.02  # Distance threshold for ICP
trans_init = np.eye(4)  # Initial transformation matrix

print("Applying point-to-point ICP...")
reg_p2p = o3d.pipelines.registration.registration_icp(
    source_pcd, target_pcd, threshold, trans_init,
    o3d.pipelines.registration.TransformationEstimationPointToPoint()
)

print("Transformation matrix:")
print(reg_p2p.transformation)
print(f"Registration fitness: {reg_p2p.fitness}")
print(f"Registration RMSE: {reg_p2p.inlier_rmse}")

# Transform the source point cloud
source_pcd.transform(reg_p2p.transformation)

# Visualize the aligned point clouds
o3d.visualization.draw_geometries([source_pcd, target_pcd], window_name="After Registration")