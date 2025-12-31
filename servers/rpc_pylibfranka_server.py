#!/usr/bin/env python3
# RPC SERVER with pylibfranka modules

import sys
import signal
import xmlrpc.server
import numpy as np
from omegaconf import OmegaConf

# Import pylibfranka modules
from pylibfranka import (
    Robot, Gripper, RobotMode, ControllerMode, 
    JointPositions, CartesianPose, JointVelocities, Torques
)

# Import Desk management utilities
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from desk_pylibfranka import Desk

# Load configuration from YAML file
config = OmegaConf.load("servers/robot_config.yaml")
ROBOT_IP = config.robot_ip
PORT = config.port

# Default home joint configuration (in radians)
HOME_POSITION = [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785]

# Franka Panda joint limits (in radians) with safety margin
JOINT_LIMITS_LOWER = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
JOINT_LIMITS_UPPER = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])


class RPCServer:
    class RequestHandler(xmlrpc.server.SimpleXMLRPCRequestHandler):
        rpc_paths = ('/RPC2',)

    def __init__(self, host='0.0.0.0', port=PORT):
        self.host = host
        self.port = port
        
        # Create server with XML-RPC functionality
        self.server = xmlrpc.server.SimpleXMLRPCServer(
            (self.host, self.port),
            requestHandler=self.RequestHandler,
            allow_none=True,
            logRequests=True
        )
        
        self.server.allow_reuse_address = True
        
        # Initialize pylibfranka instances
        self._initialize_robot()
        
        # Register methods for accessing robot functionality
        self._register_robot_methods()

    def _initialize_robot(self):
        """Initialize pylibfranka components"""
        # Initialize with None first
        self.robot = None
        self.gripper = None
        self.active_control = None
        self.desk = None
        self.speed_factor = 1.0  # Default speed factor for motion scaling
        
        # Desk credentials (can be overridden by config)
        self.desk_username = config.get('desk_username', 'admin')
        self.desk_password = config.get('desk_password', 'admin')
        
        try:
            # Initialize Desk and prepare for FCI control
            print(f"Connecting to Desk at {ROBOT_IP}...")
            self.desk = Desk(ROBOT_IP, self.desk_username, self.desk_password)
            
            print("Taking control of Desk...")
            self.desk.take_control(force=True)
            
            print("Unlocking robot...")
            self.desk.unlock()
            
            print("Disabling guiding mode...")
            self.desk.disable_guiding_mode()
            
            print("Activating FCI...")
            self.desk.activate_fci()
            
            # Connect to robot
            print(f"Connecting to robot at {ROBOT_IP}...")
            self.robot = Robot(ROBOT_IP)
            
            # Connect to gripper
            print(f"Connecting to gripper at {ROBOT_IP}...")
            self.gripper = Gripper(ROBOT_IP)
            
            # Set default collision behavior
            self._set_default_collision_behavior()
            self.robot.set_cartesian_impedance([3000, 3000, 3000, 300, 300, 300])

            
            print("Robot and gripper initialized successfully!")
            print("FCI is active and ready for control.")
            
        except Exception as e:
            print(f"Error initializing robot components: {e}")
            import traceback
            traceback.print_exc()
    
    def _set_default_collision_behavior(self):
        """Set default collision detection thresholds"""
        try:
            lower_torque_thresholds = [200.0, 200.0, 180.0, 180.0, 160.0, 140.0, 120.0]
            upper_torque_thresholds = [200.0, 200.0, 180.0, 180.0, 160.0, 140.0, 120.0]
            lower_force_thresholds = [200.0, 200.0, 200.0, 250.0, 250.0, 250.0]
            upper_force_thresholds = [200.0, 200.0, 200.0, 250.0, 250.0, 250.0]
            
            self.robot.set_collision_behavior(
                lower_torque_thresholds,
                upper_torque_thresholds,
                lower_force_thresholds,
                upper_force_thresholds,
            )
        except Exception as e:
            print(f"Warning: Could not set collision behavior: {e}")
    
    def _register_robot_methods(self):
        """Register methods to expose robot functionality via RPC"""
        # Test if robot is properly initialized
        try:
            if self.robot is not None:
                test = self.get_robot_state()
                if isinstance(test, dict) and "joint_positions" in test:
                    # Register all methods
                    self.register_function(self.get_robot_state)
                    self.register_function(self.get_joint_position)
                    self.register_function(self.get_joint_velocity)
                    self.register_function(self.get_cartesian_pose)
                    self.register_function(self.get_cartesian_position)
                    self.register_function(self.get_pose_matrix)
                    self.register_function(self.automatic_error_recovery)
                    self.register_function(self.stop_robot)
                    self.register_function(self.move_home)
                    self.register_function(self.home_robot)  # alias
                    self.register_function(self.move_to_joint_position)
                    self.register_function(self.set_parameters)
                    self.register_function(self.set_cartesian_position)
                    self.register_function(self.set_joint_impedance)
                    self.register_function(self.set_cartesian_impedance)
                    self.register_function(self.set_collision_behavior)
                    self.register_function(self.set_guiding_mode)
                    
                    # Desk management methods
                    self.register_function(self.desk_login)
                    self.register_function(self.desk_logout)
                    self.register_function(self.desk_lock)
                    self.register_function(self.desk_unlock)
                    self.register_function(self.desk_enable_guiding_mode)
                    self.register_function(self.desk_disable_guiding_mode)
                    self.register_function(self.desk_activate_fci)
                    self.register_function(self.desk_deactivate_fci)
                    self.register_function(self.desk_take_control)
                    self.register_function(self.desk_release_control)
                    self.register_function(self.desk_has_control)
                    self.register_function(self.desk_reboot)
                    self.register_function(self.desk_shutdown)
                    
                    # Gripper methods
                    if self.gripper is not None:
                        self.register_function(self.gripper_homing)
                        self.register_function(self.gripper_open)
                        self.register_function(self.gripper_close)
                        self.register_function(self.set_gripper_width)
                        self.register_function(self.get_gripper_width)
                        self.register_function(self.get_gripper_state)
                    
                    print("All robot methods registered successfully!")
                else:
                    print("Skipping registration: Robot may not be initialized.")
            else:
                print("Skipping registration: Robot is None.")
        except Exception as e:
            print(f"Skipping method registration due to error: {e}")
            import traceback
            traceback.print_exc()

    def register_function(self, function, name=None):
        """Register a function to be exposed via RPC"""
        self.server.register_function(function, name)
    
    def start(self):
        """Start the server"""
        print(f"Starting RPC server on {self.host}:{self.port}...")
        try:
            self.server.serve_forever()
        except KeyboardInterrupt:
            print("Shutting down server...")
        finally:
            self.server.server_close()
            print("Server shut down")

    # ===== Robot State Methods =====
    
    def get_robot_state(self):
        """Get current robot state"""
        if self.robot is None:
            return {"error": "Robot not initialized"}
        
        try:
            state = self.robot.read_once()
            
            # Convert to serializable format
            return {
                "joint_positions": state.q.tolist() if hasattr(state.q, 'tolist') else list(state.q),
                "joint_velocities": state.dq.tolist() if hasattr(state.dq, 'tolist') else list(state.dq),
                "cartesian_pose": state.O_T_EE.tolist() if hasattr(state.O_T_EE, 'tolist') else list(state.O_T_EE),
                "robot_mode": str(state.robot_mode),
                "time": state.time.to_sec() if hasattr(state.time, 'to_sec') else 0.0,
            }
        except Exception as e:
            return {"error": f"Failed to get robot state: {str(e)}"}
    
    def get_joint_position(self):
        """Get current joint positions"""
        if self.robot is None:
            return {"error": "Robot not initialized"}
        
        try:
            state = self.robot.read_once()
            return {
                "joint_positions": state.q.tolist() if hasattr(state.q, 'tolist') else list(state.q)
            }
        except Exception as e:
            return {"error": f"Failed to get joint positions: {str(e)}"}
    
    def get_joint_velocity(self):
        """Get current joint velocities"""
        if self.robot is None:
            return {"error": "Robot not initialized"}
        
        try:
            state = self.robot.read_once()
            return {
                "joint_velocity": state.dq.tolist() if hasattr(state.dq, 'tolist') else list(state.dq)
            }
        except Exception as e:
            return {"error": f"Failed to get joint velocities: {str(e)}"}
    
    def get_cartesian_pose(self):
        """Get current Cartesian pose as 4x4 transformation matrix"""
        if self.robot is None:
            return {"error": "Robot not initialized"}
        
        try:
            state = self.robot.read_once()
            O_T_EE = state.O_T_EE
            
            # Convert 16-element array to 4x4 matrix format
            pose_matrix = np.array(O_T_EE).reshape(4, 4, order='F')  # Column-major order
            
            # Extract position (translation) and orientation (rotation matrix)
            position = pose_matrix[:3, 3].tolist()
            orientation = pose_matrix[:3, :3].tolist()
            
            return {
                "position": position,
                "orientation": orientation,
                "full_matrix": pose_matrix.tolist()
            }
        except Exception as e:
            return {"error": f"Failed to get Cartesian pose: {str(e)}"}
    
    def get_cartesian_position(self):
        """Get current Cartesian position"""
        return self.get_cartesian_pose()
    
    def get_pose_matrix(self):
        """Get current robot pose matrix"""
        if self.robot is None:
            return {"error": "Robot not initialized"}
        
        try:
            state = self.robot.read_once()
            O_T_EE = state.O_T_EE
            pose_matrix = np.array(O_T_EE).reshape(4, 4, order='F')
            
            return {
                "pose_matrix": pose_matrix.tolist()
            }
        except Exception as e:
            return {"error": f"Failed to get pose matrix: {str(e)}"}
    
    # ===== Robot Control Methods =====
    
    def automatic_error_recovery(self):
        """Perform automatic error recovery"""
        if self.robot is None:
            return {"error": "Robot not initialized"}
        
        try:
            self.robot.automatic_error_recovery()
            return {"status": "success"}
        except Exception as e:
            return {"error": f"Failed to perform automatic error recovery: {str(e)}"}
    
    def stop_robot(self):
        """Stop currently running motion"""
        if self.robot is None:
            return {"error": "Robot not initialized"}
        
        try:
            self.robot.stop()
            return {"status": "success"}
        except Exception as e:
            return {"error": f"Failed to stop robot: {str(e)}"}
    
    def move_home(self):
        """Move robot to home position"""
        if self.robot is None:
            return {"error": "Robot not initialized"}
        
        try:
            print("Moving robot to home position...")
            return self._move_to_joint_position_internal(HOME_POSITION, duration=2.0)
        except Exception as e:
            return {"error": f"Failed to home robot: {str(e)}"}
    
    def home_robot(self):
        """Move robot to home position (alias for move_home)"""
        return self.move_home()
    
    def move_to_joint_position(self, target_positions, duration=None):
        """Move robot to target joint positions
        
        Args:
            target_positions: List of 7 joint positions in radians
            duration: Motion duration in seconds. If None, automatically calculated based on distance
        """
        if self.robot is None:
            return {"error": "Robot not initialized"}
        
        if not isinstance(target_positions, list) or len(target_positions) != 7:
            return {"error": "target_positions must be a list of 7 joint angles"}
        
        try:
            # If duration not specified, calculate based on joint distance
            if duration is None:
                state = self.robot.read_once()
                current_positions = np.array(state.q)
                target = np.array(target_positions)
                max_joint_distance = np.max(np.abs(target - current_positions))
                # Use ~0.5 rad/s as a safe speed, minimum 2 seconds
                duration = max(2.0, max_joint_distance / 0.5)
                print(f"Auto-calculated duration: {duration:.2f}s (max joint movement: {max_joint_distance:.3f} rad)")
            
            return self._move_to_joint_position_internal(target_positions, duration)
        except Exception as e:
            return {"error": f"Failed to move to joint position: {str(e)}"}
    
    def _move_to_joint_position_internal(self, target_positions, duration=3.0):
        """Internal method to move robot to target joint positions using position control"""
        import time as time_module
        start_time = time_module.time()
        
        try:
            # Start joint position control
            print(f"Starting motion (target duration: {duration}s)...")
            active_control = self.robot.start_joint_position_control(ControllerMode.JointImpedance)
            
            # Read initial state
            robot_state, dt = active_control.readOnce()
            initial_positions = np.array(robot_state.q_d if hasattr(robot_state, 'q_d') else robot_state.q)
            target = np.array(target_positions)
            
            time_elapsed = 0.0
            motion_finished = False
            iteration_count = 0
            
            # Control loop
            while not motion_finished:
                # Read robot state
                robot_state, dt = active_control.readOnce()
                time_elapsed += dt.to_sec()
                iteration_count += 1
                
                # Calculate progress (smooth trajectory using cosine)
                if time_elapsed >= duration:
                    progress = 1.0
                    motion_finished = True
                else:
                    progress = (1 - np.cos(np.pi * time_elapsed / duration)) / 2.0
                
                # Interpolate between initial and target positions
                current_positions = initial_positions + progress * (target - initial_positions)
                
                # Create and send joint position command
                joint_cmd = JointPositions(current_positions.tolist())
                
                if motion_finished:
                    joint_cmd.motion_finished = True
                
                active_control.writeOnce(joint_cmd)
                
                # Print progress every second
                if iteration_count % 1000 == 0:
                    print(f"  Progress: {progress*100:.1f}% ({time_elapsed:.2f}s / {duration:.2f}s)")
            
            wall_time = time_module.time() - start_time
            print(f"Motion completed - Control loop: {time_elapsed:.2f}s, Wall time: {wall_time:.2f}s, Iterations: {iteration_count}")
            return {"status": "success", "duration": time_elapsed, "wall_time": wall_time, "iterations": iteration_count}
            
        except Exception as e:
            # Try to stop robot on error
            try:
                self.robot.stop()
            except:
                pass
            raise e
    
    def _move_to_cartesian_pose(self, target_position, target_orientation=None, duration=None):
        """Move robot to target Cartesian pose
        
        Args:
            target_position: Target position [x, y, z] in meters
            target_orientation: Optional 3x3 rotation matrix (list of lists) or None to keep current
            duration: Motion duration in seconds. If None, automatically calculated
        """
        if self.robot is None:
            return {"error": "Robot not initialized"}
        
        if not isinstance(target_position, list) or len(target_position) != 3:
            return {"error": "target_position must be [x, y, z]"}
        
        if target_orientation is not None:
            if not isinstance(target_orientation, list) or len(target_orientation) != 3:
                return {"error": "target_orientation must be 3x3 rotation matrix"}
            for row in target_orientation:
                if not isinstance(row, list) or len(row) != 3:
                    return {"error": "target_orientation must be 3x3 rotation matrix"}
        
        try:
            # Get current state
            state = self.robot.read_once()
            current_pose_flat = state.O_T_EE
            current_pose_matrix = np.array(current_pose_flat).reshape(4, 4, order='F')
            
            # Build target pose matrix
            target_pose_matrix = np.eye(4)
            
            # Set rotation (use current if not specified)
            if target_orientation is not None:
                target_pose_matrix[:3, :3] = np.array(target_orientation)
            else:
                target_pose_matrix[:3, :3] = current_pose_matrix[:3, :3]
            
            # Set translation
            target_pose_matrix[:3, 3] = target_position
            
            # Auto-calculate duration if not specified
            if duration is None:
                current_pos = current_pose_matrix[:3, 3]
                distance = np.linalg.norm(target_pose_matrix[:3, 3] - current_pos)
                # Use 0.1 m/s as safe Cartesian speed, minimum 2 seconds
                duration = max(2, distance / 0.1)
                print(f"Auto-calculated duration: {duration:.2f}s (distance: {distance:.3f} m)")
            
            return self._move_to_cartesian_pose_internal(target_pose_matrix, duration)
            
        except Exception as e:
            return {"error": f"Failed to move to Cartesian pose: {str(e)}"}
    
    def _move_to_cartesian_pose_internal(self, target_pose_matrix, duration=2.0):
        """Internal method to move robot to target Cartesian pose"""
        import time as time_module
        from scipy.spatial.transform import Rotation, Slerp
        
        start_time = time_module.time()
        
        try:
            print(f"Starting Cartesian motion (target duration: {duration}s)...")
            # Use CartesianImpedance for Cartesian space compliance
            active_control = self.robot.start_cartesian_pose_control(ControllerMode.CartesianImpedance)
            
            # Read initial state
            robot_state, dt = active_control.readOnce()
            initial_pose = np.array(robot_state.O_T_EE).reshape(4, 4, order='F')
            
            # Extract initial and target position/orientation
            initial_pos = initial_pose[:3, 3]
            initial_rot = Rotation.from_matrix(initial_pose[:3, :3])
            
            target_pos = target_pose_matrix[:3, 3]
            target_rot = Rotation.from_matrix(target_pose_matrix[:3, :3])
            
            # Create SLERP interpolator for orientation
            key_times = [0, 1]
            key_rots = Rotation.concatenate([initial_rot, target_rot])
            slerp = Slerp(key_times, key_rots)
            
            time_elapsed = 0.0
            motion_finished = False
            iteration_count = 0
            
            # Control loop
            while not motion_finished:
                robot_state, dt = active_control.readOnce()
                time_elapsed += dt.to_sec()
                iteration_count += 1
                
                # Calculate progress
                if time_elapsed >= duration:
                    progress = 1.0
                    motion_finished = True
                else:
                    progress = (1 - np.cos(np.pi * time_elapsed / duration)) / 2.0
                
                # Interpolate position (linear)
                current_pos = initial_pos + progress * (target_pos - initial_pos)
                
                # Interpolate orientation (SLERP)
                current_rot = slerp(progress)
                
                # Reconstruct pose matrix
                current_pose = np.eye(4)
                current_pose[:3, :3] = current_rot.as_matrix()
                current_pose[:3, 3] = current_pos
                
                # Flatten to column-major order for libfranka
                pose_flat = current_pose.T.flatten().tolist()
                
                # Create and send command
                cartesian_cmd = CartesianPose(pose_flat)
                
                if motion_finished:
                    cartesian_cmd.motion_finished = True
                
                active_control.writeOnce(cartesian_cmd)
                
                if iteration_count % 1000 == 0:
                    print(f"  Progress: {progress*100:.1f}% ({time_elapsed:.2f}s / {duration:.2f}s)")
            
            wall_time = time_module.time() - start_time
            print(f"Cartesian motion completed - Control loop: {time_elapsed:.2f}s, Wall time: {wall_time:.2f}s")
            return {"status": "success", "duration": time_elapsed, "wall_time": wall_time}
            
        except Exception as e:
            try:
                self.robot.stop()
            except:
                pass
            raise e
    
    def set_cartesian_position(self, target_pose):
        """Set the Cartesian position of the robot
        
        Args:
            target_pose: Dictionary with 'position' and 'orientation' keys
        """
        if self.robot is None:
            return {"error": "Robot not initialized"}
        
        try:
            if not isinstance(target_pose, dict):
                return {"error": "target_pose must be a dictionary with 'position' and 'orientation' keys"}
            
            position = target_pose.get('position')
            orientation = target_pose.get('orientation')
            
            if position is None:
                return {"error": "target_pose must contain 'position' key"}
            
            # Use move_to_cartesian_pose to execute the motion
            return self._move_to_cartesian_pose(position, orientation)
            
        except Exception as e:
            return {"error": f"Failed to set Cartesian position: {str(e)}"}
    
    def set_joint_impedance(self, stiffness):
        """Set joint impedance (stiffness) parameters
        
        Args:
            stiffness: List of 7 stiffness values [Nm/rad] for each joint
        """
        if self.robot is None:
            return {"error": "Robot not initialized"}
        
        if not isinstance(stiffness, list) or len(stiffness) != 7:
            return {"error": "stiffness must be a list of 7 values"}
        
        try:
            self.robot.set_joint_impedance(stiffness)
            return {"status": "success"}
        except Exception as e:
            return {"error": f"Failed to set joint impedance: {str(e)}"}
    
    def set_cartesian_impedance(self, stiffness):
        """Set Cartesian impedance (stiffness) parameters
        
        Args:
            stiffness: List of 6 stiffness values [N/m, N/m, N/m, Nm/rad, Nm/rad, Nm/rad]
                      for translational (x, y, z) and rotational (rx, ry, rz) directions
        """
        if self.robot is None:
            return {"error": "Robot not initialized"}
        
        if not isinstance(stiffness, list) or len(stiffness) != 6:
            return {"error": "stiffness must be a list of 6 values"}
        
        try:
            self.robot.set_cartesian_impedance(stiffness)
            return {"status": "success"}
        except Exception as e:
            return {"error": f"Failed to set Cartesian impedance: {str(e)}"}
    
    def set_collision_behavior(self, lower_torque=None, upper_torque=None, 
                               lower_force=None, upper_force=None):
        """Set collision detection thresholds
        
        Args:
            lower_torque: List of 7 lower torque thresholds [Nm] (optional)
            upper_torque: List of 7 upper torque thresholds [Nm] (optional)
            lower_force: List of 6 lower force thresholds [N, N, N, Nm, Nm, Nm] (optional)
            upper_force: List of 6 upper force thresholds [N, N, N, Nm, Nm, Nm] (optional)
        """
        if self.robot is None:
            return {"error": "Robot not initialized"}
        
        # Use defaults if not specified
        if lower_torque is None:
            lower_torque = [20.0, 20.0, 18.0, 18.0, 16.0, 14.0, 12.0]
        if upper_torque is None:
            upper_torque = [20.0, 20.0, 18.0, 18.0, 16.0, 14.0, 12.0]
        if lower_force is None:
            lower_force = [20.0, 20.0, 20.0, 25.0, 25.0, 25.0]
        if upper_force is None:
            upper_force = [20.0, 20.0, 20.0, 25.0, 25.0, 25.0]
        
        try:
            self.robot.set_collision_behavior(
                lower_torque, upper_torque, lower_force, upper_force
            )
            return {"status": "success"}
        except Exception as e:
            return {"error": f"Failed to set collision behavior: {str(e)}"}
    
    def set_parameters(self, parameters):
        """Set robot parameters
        
        Args:
            parameters: Dictionary with optional keys:
                - 'joint_impedance': List of 7 joint stiffness values
                - 'cartesian_impedance': List of 6 Cartesian stiffness values
                - 'collision_behavior': Dict with 'lower_torque', 'upper_torque', 
                                        'lower_force', 'upper_force'
                - 'speed_factor': Speed scaling factor (0.0 to 1.0, stored for motion durations)
                - 'guiding_mode_enabled': Boolean to enable/disable guiding mode
        """
        if self.robot is None:
            return {"error": "Robot not initialized"}
        
        try:
            results = []
            
            if 'joint_impedance' in parameters:
                result = self.set_joint_impedance(parameters['joint_impedance'])
                if 'error' in result:
                    return result
                results.append('joint_impedance set')
            
            if 'cartesian_impedance' in parameters:
                result = self.set_cartesian_impedance(parameters['cartesian_impedance'])
                if 'error' in result:
                    return result
                results.append('cartesian_impedance set')
            
            if 'collision_behavior' in parameters:
                cb = parameters['collision_behavior']
                result = self.set_collision_behavior(
                    cb.get('lower_torque'),
                    cb.get('upper_torque'),
                    cb.get('lower_force'),
                    cb.get('upper_force')
                )
                if 'error' in result:
                    return result
                results.append('collision_behavior set')
            
            if 'guiding_mode_enabled' in parameters:
                enabled = parameters['guiding_mode_enabled']
                result = self.set_guiding_mode(1 if enabled else 0)
                if 'error' in result:
                    return result
                results.append(f'guiding_mode {"enabled" if enabled else "disabled"}')
            
            if 'speed_factor' in parameters:
                # Store speed factor for use in motion calculations
                self.speed_factor = max(0.0, min(1.0, float(parameters['speed_factor'])))
                results.append(f'speed_factor set to {self.speed_factor}')
            
            return {"status": "success", "parameters_set": results}
            
        except Exception as e:
            return {"error": f"Failed to set parameters: {str(e)}"}
    
    def set_guiding_mode(self, mode):
        """Set the guiding mode of the robot
        
        Uses the Desk interface to properly enable/disable guiding mode.
        
        Args:
            mode: Guiding mode (0 or False for disabled, 1 or True for enabled)
        """
        try:
            enabled = bool(mode)
            
            if self.desk is None:
                # Try to initialize desk
                result = self.desk_login()
                if 'error' in result:
                    return {"error": f"Desk not available: {result['error']}"}
            
            if enabled:
                # Enable guiding mode via Desk
                result = self.desk_enable_guiding_mode()
                if 'error' in result:
                    return result
                return {"status": "success", "message": "Guiding mode enabled via Desk"}
            else:
                # Disable guiding mode via Desk
                result = self.desk_disable_guiding_mode()
                if 'error' in result:
                    return result
                return {"status": "success", "message": "Guiding mode disabled via Desk"}
                
        except Exception as e:
            return {"error": f"Failed to set guiding mode: {str(e)}"}
    
    # ===== Gripper Methods =====
    
    def gripper_homing(self):
        """Perform gripper homing"""
        if self.gripper is None:
            return {"error": "Gripper not initialized"}
        
        try:
            success = self.gripper.homing()
            return {"status": "success" if success else "failed"}
        except Exception as e:
            return {"error": f"Failed to home gripper: {str(e)}"}
    
    def gripper_open(self, speed=0.1):
        """Open the gripper to maximum width
        
        Args:
            speed: Gripper speed (default: 0.1 m/s)
        """
        if self.gripper is None:
            return {"error": "Gripper not initialized"}
        
        try:
            # Read current state to get maximum width
            state = self.gripper.read_once()
            max_width = state.max_width if hasattr(state, 'max_width') else 0.08
            
            success = self.gripper.move(max_width, speed)
            return {"status": "success" if success else "failed"}
        except Exception as e:
            return {"error": f"Failed to open gripper: {str(e)}"}
    
    def gripper_close(self):
        """Close the gripper"""
        if self.gripper is None:
            return {"error": "Gripper not initialized"}
        
        try:
            # Use a small width for closing
            success = self.gripper.grasp(0.0, 0.1, 60.0)
            return {"status": "success" if success else "failed"}
        except Exception as e:
            return {"error": f"Failed to close gripper: {str(e)}"}
    
    def set_gripper_width(self, width):
        """Set the gripper width
        
        Args:
            width: Gripper width in meters (0 to ~0.08)
        """
        if self.gripper is None:
            return {"error": "Gripper not initialized"}
        
        try:
            success = self.gripper.move(width, 0.1)
            return {"status": "success" if success else "failed"}
        except Exception as e:
            return {"error": f"Failed to set gripper width: {str(e)}"}
    
    def get_gripper_width(self):
        """Get the current gripper width"""
        if self.gripper is None:
            return {"error": "Gripper not initialized"}
        
        try:
            state = self.gripper.read_once()
            return {"gripper_width": state.width}
        except Exception as e:
            return {"error": f"Failed to get gripper width: {str(e)}"}
    
    def get_gripper_state(self):
        """Get current gripper state"""
        if self.gripper is None:
            return {"error": "Gripper not initialized"}
        
        try:
            state = self.gripper.read_once()
            
            return {
                "width": state.width,
                "max_width": state.max_width if hasattr(state, 'max_width') else None,
                "is_grasped": state.is_grasped,
                "temperature": state.temperature,
                "time": state.time.to_sec() if hasattr(state.time, 'to_sec') else 0.0,
            }
        except Exception as e:
            return {"error": f"Failed to get gripper state: {str(e)}"}
    
    # ===== Desk Management Methods =====
    
    def desk_login(self, username=None, password=None):
        """Login to the Desk interface
        
        Args:
            username: Desk username (uses configured default if not provided)
            password: Desk password (uses configured default if not provided)
        """
        try:
            user = username or self.desk_username
            pwd = password or self.desk_password
            
            if self.desk is not None:
                try:
                    self.desk.logout()
                except:
                    pass
            
            self.desk = Desk(ROBOT_IP, user, pwd)
            return {"status": "success", "message": "Logged in successfully"}
        except Exception as e:
            return {"error": f"Failed to login: {str(e)}"}
    
    def desk_logout(self):
        """Logout from the Desk interface"""
        if self.desk is None:
            return {"error": "Not logged in"}
        
        try:
            self.desk.logout()
            self.desk = None
            return {"status": "success", "message": "Logged out successfully"}
        except Exception as e:
            return {"error": f"Failed to logout: {str(e)}"}
    
    def desk_lock(self, force=True):
        """Lock the robot brakes
        
        Args:
            force: Force the lock operation
        """
        if self.desk is None:
            # Try to auto-login
            result = self.desk_login()
            if "error" in result:
                return result
        
        try:
            self.desk.lock(force=force)
            return {"status": "success", "message": "Brakes locked", "locked": True}
        except Exception as e:
            return {"error": f"Failed to lock brakes: {str(e)}"}
    
    def desk_unlock(self, force=True):
        """Unlock the robot brakes
        
        Args:
            force: Force the unlock operation
        """
        if self.desk is None:
            # Try to auto-login
            result = self.desk_login()
            if "error" in result:
                return result
        
        try:
            self.desk.unlock(force=force)
            return {"status": "success", "message": "Brakes unlocked", "locked": False}
        except Exception as e:
            return {"error": f"Failed to unlock brakes: {str(e)}"}
    
    def desk_enable_guiding_mode(self):
        """Enable guiding mode (allows manual robot movement)"""
        if self.desk is None:
            result = self.desk_login()
            if "error" in result:
                return result
        
        try:
            self.desk.enable_guiding_mode()
            return {"status": "success", "message": "Guiding mode enabled", "guiding_mode": True}
        except Exception as e:
            return {"error": f"Failed to enable guiding mode: {str(e)}"}
    
    def desk_disable_guiding_mode(self):
        """Disable guiding mode (activates robot control)"""
        if self.desk is None:
            result = self.desk_login()
            if "error" in result:
                return result
        
        try:
            self.desk.disable_guiding_mode()
            return {"status": "success", "message": "Guiding mode disabled", "guiding_mode": False}
        except Exception as e:
            return {"error": f"Failed to disable guiding mode: {str(e)}"}
    
    def desk_activate_fci(self):
        """Activate the Franka Control Interface (FCI)"""
        if self.desk is None:
            result = self.desk_login()
            if "error" in result:
                return result
        
        try:
            self.desk.activate_fci()
            return {"status": "success", "message": "FCI activated", "fci_enabled": True}
        except Exception as e:
            return {"error": f"Failed to activate FCI: {str(e)}"}
    
    def desk_deactivate_fci(self):
        """Deactivate the Franka Control Interface (FCI)"""
        if self.desk is None:
            result = self.desk_login()
            if "error" in result:
                return result
        
        try:
            self.desk.deactivate_fci()
            return {"status": "success", "message": "FCI deactivated", "fci_enabled": False}
        except Exception as e:
            return {"error": f"Failed to deactivate FCI: {str(e)}"}
    
    def desk_take_control(self, force=False):
        """Take control of the Desk
        
        Args:
            force: Force control even if another user is in control
                   (requires physical confirmation via button press)
        """
        if self.desk is None:
            result = self.desk_login()
            if "error" in result:
                return result
        
        try:
            success = self.desk.take_control(force=force)
            if success:
                return {
                    "status": "success",
                    "message": "Control taken",
                    "has_control": True,
                    "token_id": self.desk._token.id
                }
            else:
                return {
                    "status": "failed",
                    "message": "Could not take control (another user in control)",
                    "has_control": False
                }
        except Exception as e:
            return {"error": f"Failed to take control: {str(e)}"}
    
    def desk_release_control(self):
        """Release control of the Desk"""
        if self.desk is None:
            return {"error": "Not logged in"}
        
        try:
            self.desk.release_control()
            return {"status": "success", "message": "Control released", "has_control": False}
        except Exception as e:
            return {"error": f"Failed to release control: {str(e)}"}
    
    def desk_has_control(self):
        """Check if this instance has control of the Desk"""
        if self.desk is None:
            return {"has_control": False, "message": "Not logged in"}
        
        try:
            has_control = self.desk.has_control()
            return {
                "has_control": has_control,
                "token_id": self.desk._token.id if has_control else ""
            }
        except Exception as e:
            return {"error": f"Failed to check control status: {str(e)}"}
    
    def desk_reboot(self):
        """Reboot the robot control unit"""
        if self.desk is None:
            result = self.desk_login()
            if "error" in result:
                return result
        
        try:
            self.desk.reboot()
            return {"status": "success", "message": "Robot rebooting (connections will be closed)"}
        except Exception as e:
            return {"error": f"Failed to reboot: {str(e)}"}
    
    def desk_shutdown(self):
        """Shutdown the robot control unit"""
        if self.desk is None:
            result = self.desk_login()
            if "error" in result:
                return result
        
        try:
            self.desk.shutdown()
            return {"status": "success", "message": "Robot shutting down (connections will be closed)"}
        except Exception as e:
            return {"error": f"Failed to shutdown: {str(e)}"}


def main():
    # Create server instance
    server = RPCServer(host='0.0.0.0', port=config.port)

    # Define signal handler for graceful shutdown
    def signal_handler(sig, frame):
        print("\nCtrl+C detected! Performing cleanup...")
        
        # Stop any active motions
        if server.robot is not None:
            try:
                server.robot.stop()
                print("Robot stopped successfully")
            except Exception as e:
                print(f"Error stopping robot during cleanup: {e}")
        
        # Clean up Desk connection
        if server.desk is not None:
            try:
                print("Cleaning up Desk connection...")
                server.desk.deactivate_fci()
                server.desk.lock()
                server.desk.enable_guiding_mode()
                server.desk.release_control()
                server.desk.logout()
                print("Desk cleaned up successfully")
            except Exception as e:
                print(f"Error cleaning up Desk during cleanup: {e}")
        
        print("Cleanup finished. Exiting gracefully.")
        sys.exit(0)

    # Register signal handlers for graceful shutdown
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    # Start server loop
    server.start()


if __name__ == "__main__":
    main()
