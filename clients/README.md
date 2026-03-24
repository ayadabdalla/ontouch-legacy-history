# Clients

General-purpose XML-RPC client for communicating with any hardware server over a network. The server can be anything — robot arm, gripper, sensor, or any custom device — as long as it exposes an XML-RPC interface. You can implement a matching server for any hardware you want to control remotely.

In this codebase the client is used primarily to communicate with the Franka Research 3 robot server, including its gripper.

---

## Quick Start

```python
from clients.rpc_client import RPCClient

robot = RPCClient("http://<robot-ip>:<port>/RPC2")

# Read current pose
pose = robot.call("get_pose_matrix")

# Move to a target cartesian position
robot.call("set_cartesian_position", {"position": [x, y, z], "orientation": rotation_matrix})

# Enable guiding mode
robot.call("set_guiding_mode", True)

robot.close()
```

---

## Documentation

### Overview

`RPCClient` is a thin wrapper around Python's standard `xmlrpc.client.ServerProxy`. It provides a single `call(method, *args)` interface for invoking any remote method on any XML-RPC server.

All calls are synchronous and blocking. The server URL is passed at construction time — the correct IP and port must be set in the config of whatever script is using it (e.g. `robot_url` in `calibration/conf/kalibr.yaml`).

Any hardware with a corresponding XML-RPC server can be controlled this way. The robot methods listed below are examples of what the current servers expose.

---

### Directory Structure

```
clients/
└── rpc_client.py    # RPCClient class
```

---

### Requirements

```
xmlrpc.client    # Python standard library — no extra packages needed
```

---

### `RPCClient`

```python
client = RPCClient(server_url)
```

| Method | Description |
|--------|-------------|
| `call(method_name, *args)` | Invoke a remote method and return its result |
| `close()` | Close the connection to the server |

`call()` raises `xmlrpc.client.Fault` on server-side errors and `xmlrpc.client.ProtocolError` on connection/protocol failures.

---

### Remote Methods

The following methods are supported by the robot control server:

#### Robot state

| Method | Returns |
|--------|---------|
| `get_pose_matrix()` | 4×4 transformation matrix (current TCP pose) |
| `get_cartesian_position()` | `{"position": [x, y, z], "orientation": 3×3 matrix}` |
| `get_joint_position()` | Joint angles |
| `get_joint_velocity()` | Joint velocities |

#### Robot control

| Method | Arguments | Description |
|--------|-----------|-------------|
| `set_cartesian_position(target)` | `{"position": [x,y,z], "orientation": 3×3 matrix}` | Move TCP to target pose |
| `set_guiding_mode(enable)` | `bool` | Enable/disable manual guiding mode (FR3-specific) |
| `home_robot()` | — | Move to home position |
| `automatic_error_recovery()` | — | Recover from robot error state |

#### Gripper control

| Method | Arguments | Returns |
|--------|-----------|---------|
| `set_gripper_width(width)` | `float` 0.0–1.0 | — |
| `get_gripper_width()` | — | `{"gripper_width": float}` |

Gripper width: `0.0` = fully closed, `1.0` = fully open.

---

### Error Handling

Wrap calls in try/except when robustness matters:

```python
try:
    result = robot.call("set_cartesian_position", target)
except xmlrpc.client.Fault as e:
    print(f"Server error: {e}")
except xmlrpc.client.ProtocolError as e:
    print(f"Connection error: {e}")
finally:
    robot.close()
```
