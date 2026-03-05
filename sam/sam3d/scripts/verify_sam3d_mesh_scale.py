import trimesh
import numpy as np
import os

MESH_PATH = "/home/opid30up/ontouch/sam3d_postprocessing/test_results/kiwi/sam3D_output/frame_7/mesh.obj"
POSE_PATH = "/home/opid30up/ontouch/sam3d_postprocessing/test_results/strawberry/sam3D_output/frame_3/pose.npz"

# Load mesh
mesh = trimesh.load(MESH_PATH, process=False)
vertices = mesh.vertices  # (N, 3)

# Compute bounding box extents
x_min, x_max = vertices[:, 0].min(), vertices[:, 0].max()
y_min, y_max = vertices[:, 1].min(), vertices[:, 1].max()
z_min, z_max = vertices[:, 2].min(), vertices[:, 2].max()

raw_size_x = x_max - x_min
raw_size_y = y_max - y_min
raw_size_z = z_max - z_min

raw_size = np.array([raw_size_x, raw_size_y, raw_size_z])

# Load pose (scale)
pose = np.load(POSE_PATH, allow_pickle=True)
scale = pose["scale"] # TODO: confirm variable name, is pose the full sam3d output?

# Handle scalar vs vector scale
if np.isscalar(scale) or scale.shape == ():
    scale_vec = np.array([scale, scale, scale])
else:
    scale = np.asarray(scale).reshape(-1)
    assert scale.size == 3, "Scale must be scalar or 3-vector"
    scale_vec = scale

# Apply scale
scaled_size = raw_size * scale_vec

# Print results
print("Raw (object space):")
print(f"  Width  (X): {raw_size_x:.6f}")
print(f"  Depth  (Y): {raw_size_y:.6f}")
print(f"  Height (Z): {raw_size_z:.6f}")

print("\nAfter applying SAM3D scale:")
print(f"  Width  (X): {scaled_size[0]:.6f} m")
print(f"  Depth  (Y): {scaled_size[1]:.6f} m")
print(f"  Height (Z): {scaled_size[2]:.6f} m")
