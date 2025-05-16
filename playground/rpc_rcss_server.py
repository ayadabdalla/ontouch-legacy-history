# RPC SERVER with RCSSS modules
import xmlrpc.server
import socketserver
import json
import pickle
import base64

# Import rcsss modules
import rcsss
from rcsss._core.hw import FR3Config, IKController
from rcsss.control.fr3_desk import FCI, Desk
from rcsss.control.utils import load_creds_fr3_desk
from rcsss.envs.factories import get_urdf_path

#TODO: HARD CODED VALUES
ROBOT_IP = "192.168.104.1"
USER = "Abdullah"  # Consider using environment variables for credentials
PW = '"5MrZ_ve?CK>,L4'
PORT = 8000
TCP_TRANSLATION_OFFSET = [0, 0, 0]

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
        
        # Initialize RCSSS instances
        self._initialize_rcsss()
        
        # Register methods for accessing RCSSS functionality
        self._register_rcsss_methods()
        
    def _initialize_rcsss(self):
        """Initialize RCSSS components"""
        # Initialize with None first
        self.fr3_config = None
        self.ik = None
        self.robot = None
        self.desk = None
        self.fci = None
        self.resource_manager = None
        self.realsense = None
        self.gripper = None
        
        try:
            # Initialize Desk interface
            self.desk = Desk(ROBOT_IP, USER, PW)
            # Initialize FCI
            self.fci = FCI(self.desk, unlock=False, lock_when_done=False)
            # Get URDF path
            urdf_path = get_urdf_path(
            urdf_path=None, allow_none_if_not_found=False
        )

                        
            # Set resource manager
            self.fci.__enter__()
            ik = rcsss.common.IK(urdf_path)
            robot = rcsss.hw.FR3(ROBOT_IP, ik)
            robot_cfg = FR3Config()
            robot_cfg.controller = IKController.robotics_library
            robotics_library_tcp_offset = 0.185  # measured from flange to finger tip, automatically applied by the internal controller.
            robot_cfg.tcp_offset = rcsss.common.Pose(
                rcsss.common.FrankaHandTCPOffset()
            ) * rcsss.common.Pose(translation=[0, 0, robotics_library_tcp_offset])
            gripper_cfg = rcsss.hw.FHConfig()
            gripper = rcsss.hw.FrankaHand(ROBOT_IP, gripper_cfg)
            robot.set_parameters(robot_cfg)
            self.robot = robot
            self.gripper = gripper

        except Exception as e:
            print(f"Error initializing RCSSS components: {e}")
            import traceback
            traceback.print_exc()
    
    def _register_rcsss_methods(self):
        """Register methods to expose RCSSS functionality via RPC"""
        # FR3Config methods
        # self.register_function(self.get_fr3_config_params)
        # self.register_function(self.update_fr3_config)
        
        # IK methods
        # self.register_function(self.solve_ik)
        # self.register_function(self.get_joint_limits)
        
        # Robot methods
        # self.register_function(self.get_robot_state)
        # self.register_function(self.move_robot)
        
        # Desk methods
        # self.register_function(self.desk_connect)
        # self.register_function(self.desk_disconnect)
        # self.register_function(self.desk_status)
        
        # FCI methods
        # self.register_function(self.fci_connect)
        # self.register_function(self.fci_disconnect)
        # self.register_function(self.fci_move_to_position)
        
        # Camera methods
        # self.register_function(self.get_camera_frame)
        
    # FR3Config methods
    def get_fr3_config_params(self):
        """Get FR3 configuration parameters"""
        if self.fr3_config is None:
            return {"error": "FR3Config not initialized"}
        
        try:
            # Convert FR3Config to serializable dictionary
            config_dict = {
                "controller": str(self.fr3_config.controller),
                "tcp_offset": str(self.fr3_config.tcp_offset)
                # Add other parameters as needed
            }
            return config_dict
        except Exception as e:
            return {"error": f"Failed to get FR3Config params: {str(e)}"}
    
    def update_fr3_config(self, param_name, param_value):
        """Update FR3 configuration parameter"""
        if self.fr3_config is None:
            return {"error": "FR3Config not initialized"}
        
        try:
            setattr(self.fr3_config, param_name, param_value)
            # Apply updated config to robot
            self.robot.set_parameters(self.fr3_config)
            return {"status": "success"}
        except Exception as e:
            return {"error": str(e)}
    
    # IK methods
    def solve_ik(self, target_pose):
        """Solve inverse kinematics
        
        Args:
            target_pose: Dictionary with 'position' and 'orientation' keys
        """
        if self.ik is None:
            return {"error": "IK not initialized"}
        
        try:
            # Convert dictionary to Pose object if needed
            if isinstance(target_pose, dict):
                pose = rcsss.common.Pose(
                    translation=target_pose.get('position'),
                    rotation=target_pose.get('orientation')
                )
            else:
                pose = target_pose
                
            # Solve IK
            solution = self.ik.inverse(pose)
            
            # Convert solution to serializable format
            return {
                "joint_positions": solution.tolist() if hasattr(solution, 'tolist') else list(solution),
                "status": "success"
            }
        except Exception as e:
            return {"error": f"IK error: {str(e)}"}
    
    def get_joint_limits(self):
        """Get joint limits from IK"""
        if self.ik is None:
            return {"error": "IK not initialized"}
        
        try:
            # Get joint limits from ik
            lower_limits = self.ik.lower_limits
            upper_limits = self.ik.upper_limits
            
            return {
                "lower_limits": lower_limits.tolist() if hasattr(lower_limits, 'tolist') else list(lower_limits),
                "upper_limits": upper_limits.tolist() if hasattr(upper_limits, 'tolist') else list(upper_limits)
            }
        except Exception as e:
            return {"error": str(e)}
    
    # Robot methods
    def get_robot_state(self):
        """Get current robot state"""
        if self.robot is None:
            return {"error": "Robot not initialized"}
        
        try:
            # Get current state from robot
            joint_velocity = self.robot.get_joint_velocity()
            
            # Convert to serializable format
            serializable_state = {
                # "joint_positions": state.q.tolist() if hasattr(state.q, 'tolist') else list(state.q),
                # "joint_velocities": state.dq.tolist() if hasattr(state.dq, 'tolist') else list(state.dq),
                # "tcp_pose": {
                #     "position": state.x.translation.tolist() if hasattr(state.x.translation, 'tolist') else list(state.x.translation),
                #     "orientation": state.x.rotation.as_quat().tolist() if hasattr(state.x.rotation.as_quat(), 'tolist') else list(state.x.rotation.as_quat())
                # }
                "joint_velocity":joint_velocity.tolist() if hasattr(joint_velocity, 'tolist') else list(joint_velocity),
            }
            return serializable_state
        except Exception as e:
            return {"error": f"Failed to get robot state: {str(e)}"}
    
    def move_robot(self, joint_positions):
        """Move robot to specified joint positions"""
        if self.robot is None:
            return {"error": "Robot not initialized"}
        
        try:
            # Move robot to specified joint positions
            self.robot.move_to_q(joint_positions)
            return {"status": "success"}
        except Exception as e:
            return {"error": f"Failed to move robot: {str(e)}"}

    def get_pose_matrix(self):
        """Get current robot position"""
        if self.robot is None:
            return {"error": "Robot not initialized"}
        
        try:
                pose_matrix = self.robot.get_cartesian_position().pose_matrix()
                return {"pose_matrix": pose_matrix.tolist() if hasattr(pose_matrix, 'tolist') else list(pose_matrix)}
        except Exception as e:
            return {"error": f"Failed to get pose matrix: {str(e)}"}
            
    def get_cartesian_position(self):
        if self.robot is None:
            return {"error": "Robot not initialized"}
        try:
            cartesian_position = self.robot.get_cartesian_position()
            # convert pose to dictionary
            cartesian_position = {
                "position": cartesian_position.translation(),
                "orientation": cartesian_position.rotation_m()
            }
            return {"cartesian_position": cartesian_position}
        except Exception as e:
            return {"error": f"Failed to get cartesian position: {str(e)}"}
    
    # Desk methods
    def desk_connect(self):
        """Connect to the desk"""
        if self.desk is None:
            return {"error": "Desk not initialized"}
        
        try:
            self.desk.connect()
            return {"status": "connected"}
        except Exception as e:
            return {"error": f"Failed to connect to desk: {str(e)}"}
    
    def desk_disconnect(self):
        """Disconnect from the desk"""
        if self.desk is None:
            return {"error": "Desk not initialized"}
        
        try:
            self.desk.disconnect()
            return {"status": "disconnected"}
        except Exception as e:
            return {"error": f"Failed to disconnect from desk: {str(e)}"}
    
    def desk_status(self):
        """Get desk status"""
        if self.desk is None:
            return {"error": "Desk not initialized"}
        
        try:
            # Get status according to the actual Desk API
            connected = self.desk.is_connected()
            return {"connected": connected}
        except Exception as e:
            return {"error": str(e)}
    
    # FCI methods
    def fci_connect(self):
        """Connect to the FCI"""
        if self.fci is None:
            return {"error": "FCI not initialized"}
        
        try:
            self.fci.connect()
            return {"status": "connected"}
        except Exception as e:
            return {"error": f"Failed to connect to FCI: {str(e)}"}
    
    def fci_disconnect(self):
        """Disconnect from the FCI"""
        if self.fci is None:
            return {"error": "FCI not initialized"}
        
        try:
            self.fci.disconnect()
            return {"status": "disconnected"}
        except Exception as e:
            return {"error": f"Failed to disconnect from FCI: {str(e)}"}
    
    def fci_move_to_position(self, position, orientation=None, speed=0.5):
        """Move robot to a position using FCI"""
        if self.fci is None:
            return {"error": "FCI not initialized"}
        
        try:
            # Create pose from position and orientation
            if orientation:
                pose = rcsss.common.Pose(translation=position, rotation=orientation)
            else:
                # Get current orientation if not provided
                current_state = self.robot.get_state()
                pose = rcsss.common.Pose(
                    translation=position,
                    rotation=current_state.x.rotation
                )
            
            # Move to position
            self.fci.move_to_pose(pose, speed=speed)
            return {"status": "success"}
        except Exception as e:
            return {"error": f"Failed to move robot: {str(e)}"}
    
    # Camera methods
    def get_camera_frame(self):
        """Get a frame from the camera"""
        if self.realsense is None:
            return {"error": "Camera not initialized"}
        
        try:
            # Get frame
            frame = self.realsense.get_frame()
            
            # Convert frame to base64 string for transmission
            frame_bytes = pickle.dumps(frame)
            frame_b64 = base64.b64encode(frame_bytes).decode('ascii')
            
            return {"frame": frame_b64}
        except Exception as e:
            return {"error": f"Failed to get camera frame: {str(e)}"}
        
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

    def set_cartesian_position(self, target_pose):
        """Set the Cartesian position of the robot
        
        Args:
            target_pose: Dictionary with 'position' and 'orientation' keys
        """
        if self.robot is None:
            return {"error": "Robot not initialized"}
        
        try:
            # Convert dictionary to Pose object if needed
            if isinstance(target_pose, dict):
                pose = rcsss.common.Pose(
                    translation=target_pose.get('position'),
                    rpy_vector=target_pose.get('orientation')
                )
            else:
                # return error if target_pose is not a dictionary
                return {"error": "target_pose must be a dictionary with 'position' and 'orientation' keys"}
            print(pose)
            # Set Cartesian position
            self.robot.set_cartesian_position(pose)
            return {"status": "success"}
        except Exception as e:
            return {"error": f"Failed to set Cartesian position: {str(e)}"}

    def set_gripper_width(self, width):
        """Set the gripper width
        
        Args:
            width: Gripper width (0 to 1)
        """
        if self.gripper is None:
            return {"error": "Gripper not initialized"}
        
        try:
            # Set gripper width
            self.gripper.set_normalized_width(width)
            return {"status": "success"}
        except Exception as e:
            return {"error": f"Failed to set gripper width: {str(e)}"}

    def get_gripper_width(self):
        """Get the current gripper width"""
        if self.gripper is None:
            return {"error": "Gripper not initialized"}
        
        try:
            # Get gripper width
            width = self.gripper.get_normalized_width()
            return {"gripper_width": width}
        except Exception as e:
            return {"error": f"Failed to get gripper width: {str(e)}"}
        
    def set_guiding_mode(self, mode):
        """Set the guiding mode of the robot
        
        Args:
            mode: Guiding mode (0 for disabled, 1 for enabled)
        """
        if self.robot is None:
            return {"error": "Robot not initialized"}
        
        try:
            # Set guiding mode
            print(self.robot.set_guiding_mode(mode))
            return {"status": "success"}
        except Exception as e:
            return {"error": f"Failed to set guiding mode: {str(e)}"}
        
    def automatic_error_recovery(self):
        """Perform automatic error recovery"""
        if self.robot is None:
            return {"error": "Robot not initialized"}
        
        try:
            # Perform automatic error recovery
            self.robot.automatic_error_recovery()
            return {"status": "success"}
        except Exception as e:
            return {"error": f"Failed to perform automatic error recovery: {str(e)}"}

if __name__ == "__main__":
    # Create server instance
    server = RPCServer(host='0.0.0.0', port=8000)
    
    # Register simple function
    server.register_function(lambda name: f"Hello, {name}!", "say_hello")

    # Safely register get_pose_matrix
    try:
        test = server.get_pose_matrix()
        print(test)
        if isinstance(test, dict) and "pose_matrix" in test:
            server.register_function(server.get_pose_matrix)
            server.register_function(server.set_cartesian_position)
            server.register_function(server.get_cartesian_position)
            server.register_function(server.set_gripper_width)
            server.register_function(server.get_gripper_width)
            server.register_function(server.set_guiding_mode)
            server.register_function(server.automatic_error_recovery)
            server.register_function(server.get_robot_state)
        else:
            print("Skipping registration of get_pose_matrix: Robot may not be initialized.")
    except Exception as e:
        print(f"Skipping get_pose_matrix due to error: {e}")

    # Start server loop
    server.start()
