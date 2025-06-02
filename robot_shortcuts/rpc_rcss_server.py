# RPC SERVER with RCSSS modules
import sys
import xmlrpc.server

# Import rcsss modules
import rcsss
from rcsss._core.hw import FR3Config, IKController
from rcsss.control.fr3_desk import FCI, Desk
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

    def _reinitialize_rcsss(self):
        # Get URDF path
        urdf_path = get_urdf_path(
            urdf_path=None, allow_none_if_not_found=False
        )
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
        return robot, gripper
    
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
            if robot is None:
                raise ValueError("Failed to initialize robot. Check connection and configuration.")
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
        # Safely register get_pose_matrix
        try:
            test = self.get_pose_matrix()
            if isinstance(test, dict) and "pose_matrix" in test:
                self.register_function(self.get_pose_matrix)
                self.register_function(self.set_cartesian_position)
                self.register_function(self.get_cartesian_position)
                self.register_function(self.set_gripper_width)
                self.register_function(self.get_gripper_width)
                self.register_function(self.set_guiding_mode)
                self.register_function(self.automatic_error_recovery)
                self.register_function(self.get_joint_velocity)
                self.register_function(self.gripper_close)
                self.register_function(self.gripper_open)
                self.register_function(self.home_robot)
                self.register_function(self.get_joint_position)
            else:
                print("Skipping registration of get_pose_matrix: Robot may not be initialized.")
        except Exception as e:
            print(f"Skipping get_pose_matrix due to error: {e}")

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

    # Robot methods
    def get_joint_velocity(self):
        """Get current robot state"""
        if self.robot is None:
            return {"error": "Robot not initialized"}
        
        try:
            # Get current state from robot
            joint_velocity = self.robot.get_joint_velocity()
            
            # Convert to serializable format
            serializable_state = {
                "joint_velocity":joint_velocity.tolist() if hasattr(joint_velocity, 'tolist') else list(joint_velocity),
            }
            return serializable_state
        except Exception as e:
            return {"error": f"Failed to get joint velocities: {str(e)}"}
        
    def get_joint_position(self):
        """Get current joint positions"""
        if self.robot is None:
            return {"error": "Robot not initialized"}
        
        try:
            # Get current state from robot
            joint_positions = self.robot.get_joint_position()
            
            # Convert to serializable format
            serializable_state = {
                "joint_positions": joint_positions.tolist() if hasattr(joint_positions, 'tolist') else list(joint_positions),
            }
            return serializable_state
        except Exception as e:
            return {"error": f"Failed to get joint positions: {str(e)}"}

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
                "position": cartesian_position.translation().tolist(),
                "orientation": cartesian_position.rotation_m().tolist()
            }
            return cartesian_position
        except Exception as e:
            return {"error": f"Failed to get cartesian position: {str(e)}"}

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
                return {"error": "target_pose must be a dictionary with 'position' and 'orientation' keys"}
            # Set Cartesian position
            self.robot.set_cartesian_position(pose)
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
    
    def gripper_close(self):
        """Close the gripper"""
        if self.gripper is None:
            return {"error": "Gripper not initialized"}
        
        try:
            # Close gripper
            self.gripper.grasp()
            return {"status": "success"}
        except Exception as e:
            return {"error": f"Failed to close gripper: {str(e)}"}
    
    def gripper_open(self):
        """Open the gripper"""
        if self.gripper is None:
            return {"error": "Gripper not initialized"}
        
        try:
            # Open gripper
            self.gripper.open()
            return {"status": "success"}
        except Exception as e:
            return {"error": f"Failed to open gripper: {str(e)}"}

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
            if mode:
                self.desk.enable_guiding_mode()
                print(self.robot.set_guiding_mode(mode))
                return {"status": "success - guiding mode enabled"}
            else:
                self.fci.__enter__()
                self.robot,self.gripper=self._reinitialize_rcsss()
                return {"status": "success - fci re-entered"}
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
    
    def home_robot(self):
        """Move the robot to home position"""
        if self.robot is None:
            return {"error": "Robot not initialized"}
        
        try:
            # Move robot to home position
            self.robot.move_home()
            return {"status": "success"}
        except Exception as e:
            return {"error": f"Failed to move robot to home position: {str(e)}"}


import signal
import sys

if __name__ == "__main__":
    # Create server instance
    server = RPCServer(host='0.0.0.0', port=8000)

    # Define signal handler
    def signal_handler(sig, frame):
        print("\nCtrl+C detected! Performing cleanup...")
        # Add your custom cleanup code here
        if server.robot is not None:
            try:
                server.fci.__exit__()
                server.robot.set_guiding_mode(True)
            except Exception as e:
                print(f"Error setting guiding mode during cleanup: {e}")
        print("Cleanup finished. Exiting gracefully.")
        sys.exit(0)

    # Register signal handler for graceful shutdown
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    # Start server loop
    server.start()

