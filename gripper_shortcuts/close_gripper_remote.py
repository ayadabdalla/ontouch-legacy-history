from playground.rpc_client import RPCClient

robot = RPCClient("http://172.29.4.15:8000/RPC2")
print(robot.call('set_gripper_width', float(0.5)))