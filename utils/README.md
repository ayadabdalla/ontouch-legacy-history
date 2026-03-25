# Utils

Shared utility functions used across the repository. Covers coordinate transformations, camera intrinsics, robot pose helpers, MuJoCo simulation utilities, and 3D rendering.

---

## Documentation

### Directory Structure

```
utils/
├── transformations.py    # SE(3) math: homogeneous transforms, quaternions
├── camera.py             # Camera intrinsics, pose parsing, marker helpers
├── robot.py              # Robot constants, home pose, orientation generation
├── sim.py                # MuJoCo body transforms, camera matrix computation
└── threed_rendering.py   # 3D rendering helpers
```

---

### `transformations.py`

SE(3) and quaternion utilities.

| Function | Description |
|----------|-------------|
| `rt2hom(R, t)` | Rotation matrix + translation → 4×4 homogeneous matrix |
| `hom2tq(mat)` | Homogeneous matrix → `[tx, ty, tz, qx, qy, qz, qw]` |
| `mat2quat(mat)` | Rotation matrix → quaternion `[x, y, z, w]` |
| `qua2mat(quat)` | Quaternion `[x, y, z, w]` → rotation matrix |
| `np_quat_to_scipy_quat(quat)` | Convert `wxyz` quaternion to scipy `xyzw` convention |

---

### `camera.py`

Camera intrinsics and pose parsing.

| Function | Description |
|----------|-------------|
| `calculate_intrinsic_matrix(cam_fovy, resolution)` | Compute 3×3 intrinsic matrix from field-of-view and image size (MuJoCo sign convention for `fx`) |
| `parse_pose_from_fci_info(input_str)` | Parse a 4×4 pose matrix from FCI info string |
| `parse_marker_to_camera(input_str)` | Parse a 4×4 marker-to-camera transform string |

---

### `robot.py`

FR3 robot constants and motion helpers.

**Constants:**

| Name | Description |
|------|-------------|
| `WORLD_to_ROBOTONE` | Transform from world frame to robot 1 base |
| `WORLD_to_ROBOTTWO` | Transform from world frame to robot 2 base |
| `HOME_POSE_JS` | Home joint-space configuration (7-DOF) |
| `HOME_POSE_TQ` | Home pose as translation + quaternion |
| `HOME_POSE_MATRIX` | Home pose as 4×4 matrix |

**Functions:**

| Function | Description |
|----------|-------------|
| `home_robot(sim_env)` | Command sim robot to home position and step until convergence |
| `generate_step_orientation(roll, tilt_angle, angular_step)` | Generate a circular sweep of RPY orientations for top-down inspection |

---

### `sim.py`

MuJoCo simulation helpers.

| Function | Description |
|----------|-------------|
| `get_body_transformation(data, body_id)` | Retrieve 4×4 pose matrix for a MuJoCo body |
| `compute_camera_matrices(env, camera_name)` | Compute extrinsic and intrinsic matrices for a named MuJoCo camera |
