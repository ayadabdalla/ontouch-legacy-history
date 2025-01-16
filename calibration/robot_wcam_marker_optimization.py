from scipy.optimize import minimize
import numpy as np
import os
from scipy.spatial.transform import Rotation as R
from utils.transformations import (
    inverse_transform,
    matrix_to_pos_orn,
    pos_orn_to_matrix,
)
from utils.robot import (
    WORLD_to_ROBOTTWO,
    Markers_transform
)
def matrix_to_orn(mat):
    """
    :param mat: 4x4 homogeneous transformation
    :return: tuple(position: np.array of shape (3,), orientation: np.array of shape (4,) -> quaternion xyzw)
    """
    return R.from_matrix(mat[:3, :3]).as_quat()

# script configurations
repository_directory = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
camera_name = "wrist-two"
for marker_id in range(1, 7):
    T_wcamera_in_marker = np.load(
        f"{repository_directory}/calibration/data/{camera_name}/wcamera_marker_transforms_{marker_id}.npy",
        allow_pickle=True,
    )
    T_tcp_in_robot = np.load(
        f"{repository_directory}/calibration/data/{camera_name}/robot_tcp_transforms_{marker_id}.npy",
        allow_pickle=True,
    )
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
        return np.sqrt((rel_pos**2).sum()) + np.sqrt((rel_orn**2).sum())

    def fun(x):
        rot_matrix = np.array([[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
        cam_orn = matrix_to_orn(rot_matrix)
        # convert from rotation matrix to quaternion
        h_T_c = pos_orn_to_matrix(x[:3], cam_orn)
        r_T_m = pos_orn_to_matrix(x[7:10], x[10:14])
        x[9]=0.005
        r_T_ms = [r_T_h.dot(h_T_c).dot(c_T_m) for r_T_h, c_T_m in zip(r_T_hs, c_T_ms)]
        loss = np.mean([pose_loss(r_T_ms[i], r_T_m) for i in range(len(r_T_ms))])
        return loss

    bnds = np.ones((14, 2))
    bnds[:, 0] = -1
    bnds[7:9,0]=-0.05
    bnds[9]=0
    print(bnds)

    init = np.ones(14) * 0.001
    print(Markers_transform)
    r_T_m_pose, r_T_m_orn = matrix_to_pos_orn(Markers_transform)
    # init[7:10] = r_T_m_pose
    # init[10:14] = r_T_m_orn
    rot_matrix = np.array([[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    cam_orn = matrix_to_orn(rot_matrix)
    print(f"func(init)={fun(init)}")
    res = minimize(
        fun, init, method="SLSQP", bounds=bnds, tol=1e-8, options={"maxiter": 10000}
    )

    wcamera_in_tcp = pos_orn_to_matrix(res.x[:3], cam_orn)
    print(pos_orn_to_matrix(res.x[7:10], res.x[10:14]), "robot in marker")
    print(wcamera_in_tcp, "wrist camera in tcp")
    np.save(
        f"{repository_directory}/calibration/data/{camera_name}/wcamera_tcp_transform_{marker_id}",
        wcamera_in_tcp,
        allow_pickle=True,
    )
    np.save(
        f"{repository_directory}/calibration/data/{camera_name}/robot_marker_transform_{marker_id}",
        pos_orn_to_matrix(res.x[7:10], res.x[10:14]),
        allow_pickle=True,
    )
    # save pos_orn_
