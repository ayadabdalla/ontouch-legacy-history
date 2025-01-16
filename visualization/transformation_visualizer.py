import os
import numpy as np
from utils.transformations import inverse_transform
import pyvista as pv

if __name__ == "__main__":
    repository_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    # Create a Mayavi figure
    plotter = pv.Plotter()

    print("created figure")
    # Create an array of 3D transformations

    c_T_h = []
    for i in range(1,7):
        data_point = np.load(f"{repository_path}/calibration/data/wrist-two/wcamera_tcp_transform_{i}.npy", allow_pickle=True)
        c_T_h.append(data_point)
    c_T_h = np.asarray(c_T_h)
    print(c_T_h.shape)

    # # # Visualize the transformations using arrows
    # for i,transform in enumerate(c_T_h):
    # #     # Extract the translation vector and rotation matrix from the transformation matrix
    #     transform = inverse_transform(transform)
    #     translation = transform[:3, 3]
    #     rotation = transform[:3, :3]

    #     arrow = pv.Arrow(shaft_radius=0.02, tip_radius=0.05, tip_length=0.1)
    #     # Rotate the arrow to align with the transformation
    #     arrow.rotate_x(rotation[0, 0])
    #     arrow.rotate_y(rotation[1, 0])
    #     arrow.rotate_z(rotation[2, 0])
    #     # Translate the arrow to the correct position
    #     arrow.translate(translation
    #     )
    #     # add a vertical arrow
    #     arrow2 = pv.Arrow(shaft_radius=0.02, tip_radius=0.05, tip_length=0.1)
    #     arrow2.rotate_x(0)
    #     arrow2.rotate_y(0)
    #     arrow2.rotate_z(0)
    #     arrow2.translate([0,0,0])

    #     plotter = pv.Plotter()
    #     plotter.add_mesh(arrow,color=colors[i])
    #     plotter.show()


def create_frame_from_transform(transform_matrix, base_scale=0.5):
    """
    Creates coordinate frame arrows from a 4x4 transformation matrix.
    Scales the frame based on translation magnitude.
    """
    # Extract rotation matrix and translation vector
    rotation = transform_matrix[:3, :3]
    translation = transform_matrix[:3, 3]
    
    # Calculate scale based on translation magnitude
    trans_magnitude = np.linalg.norm(translation)
    # Add 1.0 to handle zero translation case and ensure minimum scale
    scale = base_scale * (trans_magnitude)
    
    # Create origin point
    origin = [0,0,0]

    # Create direction vectors for each axis
    x_dir = rotation[:, 0]
    y_dir = rotation[:, 1]
    z_dir = rotation[:, 2]

    # Create arrows for each axis
    x_arrow = pv.Arrow(
        start=origin,
        direction=x_dir,
        shaft_radius=0.02,
        shaft_resolution=10,
        scale=translation[0]
    )
    
    y_arrow = pv.Arrow(
        start=origin,
        direction=y_dir,
        shaft_radius=0.02,
        shaft_resolution=20,
        scale=translation[1]
    )
    
    z_arrow = pv.Arrow(
        start=origin,
        direction=z_dir,
        shaft_radius=0.02,
        shaft_resolution=20,
        scale=translation[2]
    )

    return origin, x_arrow, y_arrow, z_arrow, scale

# Create a plotting window
plotter = pv.Plotter()

# # Example transformation matrices
# transforms = [
#     # Identity transform at origin
#     np.array([
#         [1, 0, 0, 0],
#         [0, 1, 0, 0],
#         [0, 0, 1, 0],
#         [0, 0, 0, 1]
#     ]),
#     # Translation + 45-degree rotation about Z
#     np.array([
#         [0.707, -0.707, 0, 4],
#         [0.707, 0.707, 0, 4],
#         [0, 0, 1, 0],
#         [0, 0, 0, 1]
#     ]),
#     # Translation + 90-degree rotation about X
#     np.array([
#         [1, 0, 0, -2],
#         [0, 0, -1, 2],
#         [0, 1, 0, 2],
#         [0, 0, 0, 1]
#     ]),
#     # Translation + arbitrary rotation
#     np.array([
#         [0.866, -0.5, 0, 3],
#         [0.433, 0.75, -0.5, -3],
#         [0.25, 0.433, 0.866, 6],
#         [0, 0, 0, 1]
#     ])
# ]
transforms = c_T_h

# Colors for different frames
frame_colors = [['red', 'green', 'blue'],  # RGB for each axis
               ['darkred', 'darkgreen', 'darkblue'],
               ['salmon', 'lightgreen', 'lightblue'],
               ['maroon', 'forestgreen', 'navy'],
               ['orange', 'lime', 'cyan'],
               ['gold', 'limegreen', 'deepskyblue']]

# Add coordinate frames for each transformation
for i, (transform, colors) in enumerate(zip(transforms, frame_colors)):
    origin, x_arrow, y_arrow, z_arrow, scale = create_frame_from_transform(transform)
    
    # Add origin point
    point = pv.PolyData(origin)
    plotter.add_mesh(point, color='black', point_size=10 * scale)
    
    # Add coordinate frame arrows
    plotter.add_mesh(x_arrow, color=colors[0])
    plotter.add_mesh(y_arrow, color=colors[1])
    plotter.add_mesh(z_arrow, color=colors[2])
    
    # Add label with translation magnitude
    translation = transform[:3, 3]
    trans_magnitude = np.linalg.norm(translation)
    label = f'Frame {i+1}\n|t| = {trans_magnitude:.2f}'
    plotter.add_point_labels([origin], [label], 
                            font_size=int(12 * scale), 
                            text_color='black')

# Add reference coordinate axes (smaller scale)
plotter.add_axes(xlabel='X', ylabel='Y', zlabel='Z')

# Set camera position for better viewing
plotter.camera_position = 'iso'
plotter.show()
