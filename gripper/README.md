# Gripper

Scripts for controlling the Franka Hand gripper, both directly over FCI and remotely via the RPC server.

---

## Quick Start

### Close gripper remotely

```bash
python gripper/scripts/close_gripper_remote.py
```

### Open gripper remotely

```bash
python gripper/scripts/open_gripper_remote.py
```

### Interactive gripper control (remote)

```bash
python gripper/scripts/gripper_interactive_remote.py
```

---

## Documentation

### Directory Structure

```
gripper/
└── scripts/
    ├── close_gripper.py              # Close gripper directly over FCI
    ├── close_gripper_remote.py       # Close gripper via RPC server
    ├── open_gripper_remote.py        # Open gripper via RPC server
    └── gripper_interactive_remote.py # Interactive width control via RPC
```

---

### Scripts

| Script | Transport | Description |
|--------|-----------|-------------|
| `close_gripper.py` | Direct FCI | Incrementally closes the Franka Hand by decrementing normalized width until fully closed. Requires direct network access to the robot. |
| `close_gripper_remote.py` | RPC | Sends a close command to the robot RPC server. |
| `open_gripper_remote.py` | RPC | Sends an open command to the robot RPC server. |
| `gripper_interactive_remote.py` | RPC | Prompts for a target normalized width and commands the gripper interactively. |

---

### Requirements

**Python packages:**
```
rcsss          # Franka robot control library
```

**For remote scripts:**
```
clients/rpc_client.py    # RPC client (from ontouch/clients)
```

**Network:**
- Direct scripts require FCI access to the robot at `ROBOT_IP = "192.168.104.1"`.
- Remote scripts connect to the RPC server (default: `http://10.42.0.175:9000/RPC2`).
