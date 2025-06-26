from playground.rpc_client import RPCClient
import sys
import termios
import tty

robot = RPCClient("http://172.29.4.15:8079/RPC2")

def getch():
    """Get a single character from stdin without pressing Enter."""
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setraw(sys.stdin.fileno())
        char = sys.stdin.read(1)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
    return char
# robot.call('set_gripper_width', 0.26)  # Close the gripper initially
robot.call('set_gripper_width', 1)
gripper_width = robot.call('get_gripper_width')['gripper_width']  # Get initial gripper width
print(gripper_width)
increment = 0.01  # Increment value

print("Press '+' to increase gripper width, '-' to decrease, and 'q' to quit.")
print("Press any key to start...")

while True:
    char = getch()
    
    if char == '+':
        gripper_width += increment
        robot.call('set_gripper_width', float(gripper_width))
        print(f"Gripper width increased to: {gripper_width:.3f}")
        
    elif char == '-':
        gripper_width = max(0.0, gripper_width - increment)  # Ensure width doesn't go below 0
        robot.call('set_gripper_width', float(gripper_width))
        print(f"Gripper width decreased to: {gripper_width:.3f}")
        
    elif char == 'q':
        print("Exiting...")
        break

    elif char == 'g':
        robot.call('set_guiding_mode', True)
        print("Guiding mode enabled.")
        
    elif char == 'h':
        robot.call('set_guiding_mode', False)
        print("Guiding mode disabled.")
        
    elif char == '\x03':  # Ctrl+C
        print("\nExiting...")
        break