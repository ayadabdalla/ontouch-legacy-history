import sys
from scipy.optimize import minimize, rosen, rosen_der
import numpy as np
from omegaconf import OmegaConf
import hydra
import os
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
camera_name = "orbbec"
for id in range(0, 100):
    # check if the file exists
    if os.path.exists(f"{repository_directory}/calibration/data/{camera_name}/image_transform_{id}.npy"):
        T_wcamera_in_marker = np.load(
            f"{repository_directory}/calibration/data/{camera_name}/image_transform_{id}.npy",
            allow_pickle=True,
        )
        T_tcp_in_robot = np.load(
            f"{repository_directory}/calibration/data/{camera_name}/image_transform_{id}.npy",
            allow_pickle=True,
        )
    else:
        continue
    T_wcamera_marker_filtered = T_wcamera_in_marker
    indeces = []
    for i, T in enumerate(T_wcamera_in_marker):
        if T is None:
            indeces.append(i)
    c_T_ms = np.delete(T_wcamera_marker_filtered, indeces, axis=0)
    r_T_hs = np.delete(T_tcp_in_robot, indeces, axis=0)

    def pose_loss(a, b):
        a_T_b = inverse_transform(a).dot(b)
        rel_pos, rel_orn = matrix_to_pos_orn(a_T_b)
        return np.sqrt((rel_pos**2).sum()) * 50 + np.sqrt((rel_orn**2).sum())

    def fun(x):
        # x contains:
        # 0-2: camera position in robot base
        # 3-6: camera orientation in robot base (quaternion)
        # 7-9: marker position in robot TCP
        # 10-13: marker orientation in robot TCP (quaternion)
        
        # Camera to robot base transform (r_T_c)
        r_T_c = pos_orn_to_matrix(x[:3], x[3:7])
        
        # Marker to robot TCP transform (h_T_m)
        h_T_m = pos_orn_to_matrix(x[7:10], x[10:14])
        
        # For each observation, compute expected marker pose in robot base:
        # r_T_m_expected = r_T_h * h_T_m
        # And camera-observed marker pose transformed to robot base:
        # r_T_m_observed = r_T_c * c_T_m
        
        # Then compare all r_T_m_expected with r_T_m_observed
        losses = []
        for r_T_h, c_T_m in zip(r_T_hs, c_T_ms):
            r_T_m_expected = r_T_h.dot(h_T_m)
            r_T_m_observed = r_T_c.dot(c_T_m)
            losses.append(pose_loss(r_T_m_expected, r_T_m_observed))
        
        return np.mean(losses)

    # Set bounds - position can vary, orientation (quaternion) should be normalized
    bnds = np.ones((14, 2))
    bnds[:, 0] = -np.inf  # No lower bound on positions
    bnds[:, 1] = np.inf   # No upper bound on positions
    # For quaternion components (indices 3-6 and 10-13)
    for i in [3,4,5,6,10,11,12,13]:
        bnds[i, 0] = -1.0
        bnds[i, 1] = 1.0

    # Initial guess
    init = np.zeros(14)
    # Initialize camera pose (r_T_c) - assuming camera is roughly in front of robot
    init[0] = 0.5  # x position
    init[1] = 0.0  # y position
    init[2] = 0.5  # z position
    init[3:7] = [0, 0, 0, 1]  # identity quaternion
    
    # Initialize marker pose (h_T_m) - assuming marker is roughly in front of TCP
    init[7] = 0.0   # x position
    init[8] = 0.0   # y position
    init[9] = 0.1   # z position
    init[10:14] = [0, 0, 0, 1]  # identity quaternion

    print(f"Initial loss: {fun(init)}")
    
    # Add constraint for quaternion normalization
    constraints = [
        {'type': 'eq', 'fun': lambda x: np.linalg.norm(x[3:7]) - 1},  # camera orientation
        {'type': 'eq', 'fun': lambda x: np.linalg.norm(x[10:14]) - 1}  # marker orientation
    ]

    res = minimize(
        fun, init, method='SLSQP', 
        bounds=bnds, 
        constraints=constraints,
        tol=1e-8, 
        options={'maxiter': 10000}
    )

    # Extract results
    r_T_c = pos_orn_to_matrix(res.x[:3], res.x[3:7])  # robot base to camera
    h_T_m = pos_orn_to_matrix(res.x[7:10], res.x[10:14])  # TCP to marker
    
    print("Optimization results:")
    print(f"Robot base to camera transform:\n{r_T_c}")
    print(f"TCP to marker transform:\n{h_T_m}")
    
    # Save the transforms
    np.save(
        f"{repository_directory}/calibration/data/{camera_name}/robotbase_camera_transform_{marker_id}",
        r_T_c,
        allow_pickle=True,
    )
    np.save(
        f"{repository_directory}/calibration/data/{camera_name}/tcp_marker_transform_{marker_id}",
        h_T_m,
        allow_pickle=True,
    )