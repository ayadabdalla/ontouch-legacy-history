import numpy as np
import trimesh

# -------- CONFIG -------- #
OBJ_PATH = "/home/opid30up/ontouch/sam3d_postprocessing/test_results/sam3D_output/frame_0/mesh.obj"
SCALE_PATH = "/home/opid30up/ontouch/sam3d_postprocessing/test_results/sam3D_output/frame_0/pose.npz"

AXIS_MAX = 0.10        # 10 cm
AXIS_STEP = 0.005      # 0.5 cm
SPHERE_RADIUS = 0.0015 # 1.5 mm
# ------------------------ #

# Load mesh
mesh = trimesh.load(OBJ_PATH, process=False)

# Load scale
scale = np.load(SCALE_PATH, allow_pickle=True)
scale = scale["scale"]

# Handle scale shape
if np.isscalar(scale):
    scale_vec = np.array([scale, scale, scale])
else:
    scale = np.array(scale).reshape(-1)
    assert scale.size == 3, "Scale must be scalar or 3D"
    scale_vec = scale

print("Applying scale:", scale_vec)

# Apply scale to mesh vertices
mesh.vertices *= scale_vec

# ---------------- SCENE ---------------- #

scene = trimesh.Scene()
scene.add_geometry(mesh)

# Generate axis values
axis_vals = np.arange(0.0, AXIS_MAX + AXIS_STEP, AXIS_STEP)

def add_axis_spheres(points, color):
    for p in points:
        sphere = trimesh.creation.icosphere(
            radius=SPHERE_RADIUS,
            subdivisions=2
        )
        sphere.apply_translation(p)
        sphere.visual.vertex_colors = color
        scene.add_geometry(sphere)

# X axis (red)
x_pts = np.stack([axis_vals, np.zeros_like(axis_vals), np.zeros_like(axis_vals)], axis=1)
add_axis_spheres(x_pts, [255, 0, 0, 255])

# Y axis (green)
y_pts = np.stack([np.zeros_like(axis_vals), axis_vals, np.zeros_like(axis_vals)], axis=1)
add_axis_spheres(y_pts, [0, 255, 0, 255])

# Z axis (blue)
z_pts = np.stack([np.zeros_like(axis_vals), np.zeros_like(axis_vals), axis_vals], axis=1)
add_axis_spheres(z_pts, [0, 0, 255, 255])

# ---------------- SHOW ---------------- #

scene.show()
