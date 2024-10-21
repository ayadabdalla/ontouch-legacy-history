import numpy as np

HOME_POSE_JS = np.array([0, -np.pi / 4, 0, -3 * np.pi / 4, 0, np.pi / 2, np.pi / 4])  # joint space
HOME_POSE_TQ = np.array([
    3.06798583e-01, -2.37172914e-06, 4.86532404e-01, 9.99999903e-01,
    6.46667196e-06, -4.38985350e-04, 2.62289414e-05
])  # translation and quaternion
HOME_POSE_MATRIX = np.array([
    [9.99999615e-01, 1.29563709e-05, -8.77970277e-04, 3.06798583e-01],
    [1.29103144e-05, -9.99999999e-01, -5.24635553e-05, -2.37172914e-06],
    [-8.77970955e-04, 5.24522002e-05, -9.99999613e-01, 4.86532404e-01],
    [0.00000000e00, 0.00000000e00, 0.00000000e00, 1.00000000e00],
])

def home_robot(sim_env):
    """Move robot immediately to home position with maximum speed."""
    sim_env.unwrapped.robot.move_home()
    sim_env.get_wrapper_attr("sim").step_until_convergence()
