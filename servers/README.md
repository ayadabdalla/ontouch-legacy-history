# Servers

XML-RPC servers that expose hardware over the network. Any hardware with a server here can be controlled from anywhere in the codebase through `clients/rpc_client.py`. Adding support for new hardware means writing a new server in this folder — no changes needed elsewhere.

Currently implemented: **Franka Research 3 arm + gripper** (two backends: `pylibfranka` on this branch, `rcsss` on a separate branch).

---

## Quick Start

```bash
python servers/rpc_pylibfranka_server.py
```

Configure via `servers/config/robot_server.yaml`:

```yaml
robot_ip: 172.29.4.15
user: ...
password: ...
urdf_path: /path/to/fr3.urdf
port: 8079
tcp_translation_offset: 0.15   # flange to fingertip in metres
```

The server binds to `0.0.0.0:<port>` and is reachable at `http://<host>:<port>/RPC2`.

---

## Documentation

### Overview

Each server is a `SimpleXMLRPCServer` wrapper around a hardware SDK. On startup it initialises the hardware and registers methods. Any XML-RPC client — including `clients/RPCClient` — can then call those methods by name over the network.

The pattern is the same regardless of hardware:

```python
import xmlrpc.server

class MyHardwareServer:
    def __init__(self, host="0.0.0.0", port=8080):
        self.server = xmlrpc.server.SimpleXMLRPCServer((host, port), allow_none=True)
        self._init_hardware()
        self.server.register_function(self.my_method)

    def my_method(self):
        return {"value": self.hw.read()}

    def start(self):
        self.server.serve_forever()
```

Point an `RPCClient` at `http://<host>:<port>/RPC2` and call `client.call("my_method")`.

---

### Directory Structure

```
servers/
└── rpc_pylibfranka_server.py    # FR3 server using pylibfranka (this branch)
```

> An `rcsss`-based FR3 server lives on a separate branch and exposes the same method interface, making the two backends interchangeable from the client's perspective.

---

### Requirements

```
pylibfranka    # Franka robotics SDK (this branch)
omegaconf
xmlrpc         # Python standard library
```

---

### FR3 Server (`rpc_pylibfranka_server.py`)

Wraps the `pylibfranka` library. On startup it unlocks the robot via the Desk interface, enters FCI mode, and initialises the FR3 arm and Franka Hand gripper. When guiding mode is disabled the server re-enters FCI and reinitialises the robot/gripper so motion control is immediately available without restarting. On `SIGINT` / `SIGTERM` the server exits FCI cleanly and leaves the robot in guiding mode.

#### Exposed methods

**Robot state**

| Method | Returns |
|--------|---------|
| `get_pose_matrix()` | `{"pose_matrix": [[...4×4...]]}` |
| `get_cartesian_position()` | `{"position": [x,y,z], "orientation": [[...3×3...]]}` |
| `get_joint_position()` | `{"joint_positions": [7 values]}` |
| `get_joint_velocity()` | `{"joint_velocity": [7 values]}` |

**Robot control**

| Method | Arguments | Description |
|--------|-----------|-------------|
| `set_cartesian_position(target)` | `{"position": [x,y,z], "orientation": [r,p,y]}` | Move TCP to target pose |
| `set_guiding_mode(mode)` | `bool` | Enable guiding mode or re-enter FCI for motion control |
| `automatic_error_recovery()` | — | Recover from robot error state |
| `home_robot()` | — | Move to home position |

**Gripper control**

| Method | Arguments | Returns |
|--------|-----------|---------|
| `set_gripper_width(width)` | `float` 0.0–1.0 | — |
| `get_gripper_width()` | — | `{"gripper_width": float}` |
| `gripper_close()` | — | Grasp |
| `gripper_open()` | — | Open fully |
