# Robot

Scripts for controlling the FR3 robot arm: homing, Cartesian and joint-space moves, pose reading, guiding mode, and trajectory rollout. Most scripts communicate via the RPC server.

---

## Quick Start

### Send robot to home position (remote)

```bash
python robot/scripts/home_robot.py
```

### Read current end-effector pose

```bash
python robot/scripts/read_current_pose.py          # direct FCI
python robot/scripts/read_current_pose_client.py   # via RPC
```

### Move to a specific pose (remote)

```bash
python robot/scripts/move_to_position_client.py
```

---

## Documentation

### Directory Structure

```
robot/
└── scripts/
    ├── home_robot.py                     # Send robot to home via RPC
    ├── move_robot.py                     # Move robot to target pose via RPC
    ├── move_to_position_client.py        # Move to hardcoded target position via RPC
    ├── read_current_pose.py              # Read current pose directly over FCI
    ├── read_current_pose_client.py       # Read current pose via RPC
    ├── relative_orient_robot_remote.py   # Apply a relative orientation delta via RPC
    ├── rollout_trajectory.py             # Replay a saved joint trajectory via RPC
    └── set_guiding_mode.py               # Enable/disable guiding (gravity compensation) mode
```

---

### Requirements

**Python packages:**
```
rcsss          # Franka robot control library (for direct scripts)
```

**For RPC scripts:**
```
clients/rpc_client.py    # RPC client (from ontouch/clients)
```

**Network:**
- Direct scripts connect to `ROBOT_IP = "192.168.104.1"` over FCI.
- RPC scripts connect to the robot server (default: `http://10.42.0.175:9000/RPC2`).
