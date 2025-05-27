import cv2
import numpy as np
from playground.rpc_client import RPCClient


robot = RPCClient("http://172.29.4.15:8000/RPC2")

# print(robot.call("set_guiding_mode", False))
print(robot.call("set_guiding_mode", True))
# print(robot.call("set_guiding_mode", False))

# dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
cv2.imshow("Dummy Frame", np.zeros((480, 640, 3), dtype=np.uint8))
cv2.waitKey(0)
# print(robot.call("set_guiding_mode", False))
# Get the current pose of the robot
for i in range(10):
    current_pose = np.array(robot.call("get_pose_matrix"))
    print(f"Current pose {i}: {current_pose}")
    # print(robot.call("get_guiding_mode", "D20955"))
    # print(robot.call("get_guiding_mode", "D20866"))
    # print(robot.call("get_guiding_mode", "D20866", "D20955"))
# print(robot.call("set_guiding_mode", False))
