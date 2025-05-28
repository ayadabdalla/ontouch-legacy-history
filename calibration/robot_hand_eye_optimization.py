import sys
from scipy.optimize import minimize
import numpy as np
import os
from playground.rs_json_analyzer import load_json
from utils.transformations import (
    inverse_transform,
    matrix_to_pos_orn,
    pos_orn_to_matrix,
)
from utils.robot import (
    WORLD_to_ROBOTTWO,
)

# script configurations
repository_directory = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
print(f"Repository directory: {repository_directory}")
# camera_name = "orbbec"
camera_name = "d405_hand_mounted"

Ts_marker_board_in_camera = []
Ts_tcp_in_robot = []

# # get all files that start with "image_transform_"
# camera_files = [
#     f for f in os.listdir(f"{repository_directory}/calibration/data/{camera_name}")
#     if f.startswith("image_transform_") and f.endswith(".npy")
# ]
# # get all files that start with "pose_"
# robot_files = [
#     f for f in os.listdir(f"{repository_directory}/calibration/data/{camera_name}")
#     if f.startswith("pose_") and f.endswith(".npy")
# ]

# in a directory load all the json files
directory_path =f"/home/epon04yc/ontouch/rgbd_data/scan_20250528_153210"
annotated_files = []
for root, _, files in os.walk(directory_path):
    annotated_files.extend(
        [os.path.join(root, f) for f in files if f.startswith("annotated_") and f.endswith(".png")]
    )
print(f"Found {len(annotated_files)} annotated files in {directory_path}")
# get all json files in the directory
json_files = []
for root, _, files in os.walk(directory_path):
    json_files.extend([os.path.join(root, f) for f in files if f.endswith('.json') and f.startswith('metadata_')])
print(f"Found {len(json_files)} JSON files in {root}")
# load all json files
# filter based only fils with 4 padded number at the end of the file name that exists in the annotated files
json_files = [
    f for f in json_files if f.split("/")[-1].split("_")[-1].split(".")[0].isdigit() and
    f.split("/")[-1].split("_")[-1].split(".")[0].zfill(4) in [af.split("_")[-1].split(".")[0].zfill(4) for af in annotated_files]
]
print(f"Found {len(json_files)} JSON files in {directory_path} that match the annotated files")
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
camera_board_poses = []
for data in json_data:
    if "kalibr_detection" in data and "camera_to_board_transform" in data["kalibr_detection"]:
        camera_board_poses.append(data["kalibr_detection"]["camera_to_board_transform"])
# convert to numpy array
camera_board_poses = np.array(camera_board_poses)
# print the number of camera board poses loaded
print(camera_board_poses.shape)
# # get the files that ends with the same number _number.npy in both lists
# for camera_file in camera_files:
#     id = camera_file.split("_")[-1].split(".")[0]
#     robot_file = f"pose_{id}.npy"
#     if robot_file in robot_files:
#         T_marker_board_in_camera = np.load(
#             f"{repository_directory}/calibration/data/{camera_name}/{camera_file}",
#             allow_pickle=True,
#         )
#         T_tcp_in_robot = np.load(
#             f"{repository_directory}/calibration/data/{camera_name}/{robot_file}",
#             allow_pickle=True,
#         )
#         # append the transform to the list
#         Ts_marker_board_in_camera.append(T_marker_board_in_camera)
#         Ts_tcp_in_robot.append(T_tcp_in_robot)
#         print(robot_file)
#         print(camera_file)
#     else:
#         continue
# print(f"Loaded {len(Ts_marker_board_in_camera)} transforms from camera to marker board")
# print(f"Loaded {len(Ts_tcp_in_robot)} transforms from robot to marker board")
# invert all markers to camera transforms
# c_T_ms = Ts_marker_board_in_camera
# r_T_hs = Ts_tcp_in_robot

c_T_ms = camera_board_poses
r_T_hs = robot_cartesian_poses
def pose_loss(a, b):
    a_T_b = inverse_transform(a).dot(b)
    rel_pos, rel_orn = matrix_to_pos_orn(a_T_b)
    return np.sqrt((rel_pos**2).sum()) * 50 + np.sqrt((rel_orn**2).sum())

def fun(x):
    # Extract hand-to-camera and robot-to-marker transformations
    h_T_c = pos_orn_to_matrix(x[:3], x[3:7])
    r_T_m = pos_orn_to_matrix(x[7:10], x[10:14])
    
    losses = []
    for r_T_h, c_T_m in zip(r_T_hs, c_T_ms):
        # Compute predicted camera-to-marker transformation
        # c_T_m_pred = c_T_h * h_T_r * r_T_m
        h_T_r = inverse_transform(r_T_h)
        c_T_h = inverse_transform(h_T_c)
        c_T_m_pred = c_T_h.dot(h_T_r).dot(r_T_m)
        
        # Use your existing pose_loss function
        loss = pose_loss(c_T_m, c_T_m_pred)
        losses.append(loss)
    
    return np.mean(losses)


# # Set bounds - position can vary, orientation (quaternion) should be normalized
bnds = np.ones((14, 2))
bnds[:, 0] = -np.inf  # No lower bound on positions
bnds[:, 1] = np.inf   # No upper bound on positions
# For quaternion components (indices 3-6 and 10-13)
for i in [3,4,5,6,10,11,12,13]:
    bnds[i, 0] = -1.0
    bnds[i, 1] = 1.0

# Initial guess
init = np.zeros(14)
# Initialize camera pose (r_T_c) - assuming camera is roughly above the robot looking down with z away from camera lens
init[0] = 0  # x position
init[1] = 0  # y position
init[2] = 0  # z position
init[3:7] = [0, 0, 0, 1]  # identity quaternion

# Initialize marker_board pose (h_T_m) - assuming marker_board is roughly in front of TCP
init[7] = 0   # x position
init[8] = 0   # y position
init[9] = 0   # z position
init[10:14] = [0, 0, 0, 1]  # identity quaternion

print(f"Initial loss: {fun(init)}")

# Add constraint for quaternion normalization
constraints = [
    {'type': 'eq', 'fun': lambda x: np.linalg.norm(x[3:7]) - 1},  # camera orientation
    {'type': 'eq', 'fun': lambda x: np.linalg.norm(x[10:14]) - 1}  # marker_board orientation
]

res = minimize(
    fun, init, method='SLSQP', 
    bounds=bnds, 
    constraints=constraints,
    tol=1e-8, 
    options={'maxiter': 10000}
)

# Extract results
h_T_c = pos_orn_to_matrix(res.x[:3], res.x[3:7])
r_T_m = pos_orn_to_matrix(res.x[7:10], res.x[10:14])

print("Optimization results:")
print(f"camera in robot base transform:\n{h_T_c}")
print(f"marker_board in TCP transform:\n{r_T_m}")

os.makedirs(f"{repository_directory}/calibration/data/{camera_name}", exist_ok=True)
np.save(
    f"{repository_directory}/calibration/data/{camera_name}/hand_camera_transform_{camera_name}_fr4",
    h_T_c,
    allow_pickle=True,
)
np.save(
    f"{repository_directory}/calibration/data/{camera_name}/marker_robot_transform_{camera_name}_fr4",
    r_T_m,
    allow_pickle=True,
)

# run it again initializing the camera pose with the result of the previous optimization
init = np.zeros(14)
# Initialize camera pose (h_T_c) - assuming camera is roughly above the robot looking down with z away from camera lens
init[0] = h_T_c[0, 3]  # x position
init[1] = h_T_c[1, 3]  # y position
init[2] = h_T_c[2, 3]  # z position
init[3:7] = res.x[3:7] # orientation quaternion
# Initialize marker_board pose (r_T_m) - assuming marker_board is roughly in front of TCP
init[7] = r_T_m[0, 3]  # x position
init[8] = r_T_m[1, 3]  # y position
init[9] = r_T_m[2, 3]  # z position
init[10:14] = res.x[10:14] # orientation quaternion
print(f"Initial loss: {fun(init)}")
# Add constraint for quaternion normalization
constraints = [
    {'type': 'eq', 'fun': lambda x: np.linalg.norm(x[3:7]) - 1},  # camera orientation
    {'type': 'eq', 'fun': lambda x: np.linalg.norm(x[10:14]) - 1}  # marker_board orientation
]
res = minimize(
    fun, init, method='SLSQP', 
    bounds=bnds, 
    constraints=constraints,
    tol=1e-8, 
    options={'maxiter': 10000}
)
# Extract results
h_T_c = pos_orn_to_matrix(res.x[:3], res.x[3:7])
r_T_m = pos_orn_to_matrix(res.x[7:10], res.x[10:14])
print("Optimization results:")
print(f"camera in hand transform:\n{h_T_c}")
print(f"marker_board in robot transform:\n{r_T_m}")
# Save the transforms
np.save(
    f"{repository_directory}/calibration/data/{camera_name}/hand_camera_transform_{camera_name}_fr4",
    h_T_c,
    allow_pickle=True,
)
np.save(
    f"{repository_directory}/calibration/data/{camera_name}/marker_robot_transform_{camera_name}_fr4",
    r_T_m,
    allow_pickle=True,
)