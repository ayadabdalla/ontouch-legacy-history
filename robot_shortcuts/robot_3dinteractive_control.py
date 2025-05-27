import signal
import sys
import cv2
import glfw
import numpy as np
from OpenGL.GL import *
from playground.rpc_client import RPCClient
from pyorbbecsdk import AlignFilter, Config, OBSensorType, OBStreamType, Pipeline
from utils.orbbec_utils import frame_to_bgr_image
from scipy.spatial.transform import Rotation as R
from digit_interface import DigitHandler,Digit
import time

MIN_DEPTH = 20  # mm
MAX_DEPTH = 10000  # mm
CONTROL_INCREMENT = 0.02  # Amount to move joints per keypress
ROTATION_INCREMENT = 0.1  # Amount to rotate joints per keypress

# camera intrinsics
fx= 1124.38
fy= 1123.93
cx= 951.31
cy= 543.694

# camera extrinsics
extrinsics = np.array([[-0.03704623734200401, -0.9991748636603652, -0.016648367129863853, 0.600499526933282],
 [-0.9992803240078048, 0.03717572248106788, -0.007536558157928927, -0.19401345904144687],
 [0.008149254546099802, 0.016357184577470783, -0.9998330021373778, 1.2010664435328204],
 [0, 0, 0, 1]])

# Recording lists
recordings = {'timestamps': [], 'robot_poses': [], 'gripper_widths': [], 'digit1_frames': [], 'digit2_frames': [], 'color_images': [], 'depth_data': [], 'metadata': {}, 'gripper_state': []}

def initialize_digit(serial: str):
    """
    Initialize the Digit device with the given serial number.
    """
    digit = Digit(serial)
    digit.connect()
    return digit


def mouse_callback(window, button, action, mods):
    """
    GLFW mouse callback to get pixel coordinates from mouse clicks.
    """
    translation =[]
    if action != glfw.PRESS:
        return

    # Get cursor position in window coordinates (top-left origin)
    xpos, ypos = glfw.get_cursor_pos(window)

    # Get window size and OpenGL viewport
    width, height = glfw.get_framebuffer_size(window)

    # Convert to image pixel coordinates
    pixel_x = int(xpos)
    pixel_y = int(height - ypos)  # OpenGL origin is bottom-left
    pixel_z = depth_data[1080-pixel_y, pixel_x]

    if pixel_z <= 250 or pixel_z >= 5000:
        print("Invalid depth value")
        return
    else:
        pixel_y = 1080 - pixel_y
        translation.append((pixel_x - cx) * pixel_z / fx / 1000.0)
        translation.append((pixel_y - cy) * pixel_z / fy / 1000.0)
        translation.append(pixel_z / 1000.0)
        print(f"Mouse clicked at pixel coordinates: ({pixel_x}, {pixel_y}, {pixel_z})")
        current_pose = np.array(robot.call("get_pose_matrix")['pose_matrix'])
        rotation = current_pose[:3, :3]
        current_rotation = R.from_matrix(rotation).as_euler('xyz', degrees=False)
        current_rotation = current_rotation.tolist()
        # Apply extrinsics to translation
        translation = np.dot(extrinsics[:3, :3], translation) + extrinsics[:3, 3]
        translation = translation.tolist()
        print(f"Transformed translation: {translation}")
        print(robot.call("set_cartesian_position", {
            "position": translation,
            "orientation": current_rotation
        }))

    # You can now store or use pixel_x, pixel_y to index into color/depth

def key_callback(window, key, scancode, action, mods):
    """
    GLFW key callback to interactively control joint positions.
    """
    print(robot.call("automatic_error_recovery"))
    if action != glfw.PRESS and action != glfw.REPEAT:
        return  # Ignore key releases
    current_pose = np.array(robot.call("get_pose_matrix")['pose_matrix'])
    current_translation = current_pose[:3,3]
    rotation = current_pose[:3, :3]
    current_rotation = R.from_matrix(rotation).as_euler('xyz', degrees=False)
    if key == glfw.KEY_D:
        current_translation[0] += CONTROL_INCREMENT
    elif key == glfw.KEY_A:
        current_translation[0] -= CONTROL_INCREMENT
    elif key == glfw.KEY_W:
        current_translation[1] += CONTROL_INCREMENT
    elif key == glfw.KEY_S:
        current_translation[1] -= CONTROL_INCREMENT
    elif key == glfw.KEY_Q:
        current_translation[2] += CONTROL_INCREMENT
    elif key == glfw.KEY_Z:
        current_translation[2] -= CONTROL_INCREMENT
    elif key == glfw.KEY_I:
        current_rotation = np.add(current_rotation, [0, 0, ROTATION_INCREMENT])
    elif key == glfw.KEY_K:
        current_rotation = np.add(current_rotation, [0, 0, -ROTATION_INCREMENT])
    elif key == glfw.KEY_L:
        current_rotation = np.add(current_rotation, [0, ROTATION_INCREMENT, 0])
    elif key == glfw.KEY_J:
        current_rotation = np.add(current_rotation, [0, -ROTATION_INCREMENT, 0])
    elif key == glfw.KEY_U:
        current_rotation = np.add(current_rotation, [ROTATION_INCREMENT, 0, 0])
    elif key == glfw.KEY_O:
        current_rotation = np.add(current_rotation, [-ROTATION_INCREMENT, 0, 0])
    elif key == glfw.KEY_T:
        grip = robot.call("get_gripper_width")["gripper_width"]
        print(grip)
        print(robot.call("set_gripper_width",float(np.clip(grip + 0.2, 0, 1))))
        return
    elif key == glfw.KEY_R:
        grip = robot.call("get_gripper_width")["gripper_width"]
        print(grip)
        print(robot.call("set_gripper_width",float(np.clip(grip - 0.2, 0, 1))))
        return
    elif key == glfw.KEY_G:
        try:
            print(robot.call("set_guiding_mode", True))
        except Exception as e:
            print(f"Error setting guiding mode: {e}")
            return
    elif key == glfw.KEY_H:
        print(robot.call("set_guiding_mode", False))
        return
    elif key == glfw.KEY_B:
        print(robot.call("gripper_open"))
        gripper_state = True
        # for i in range(100):
        #     digit.set_intensity_rgb(0, 0, 15)
        #     current_frame = digit.get_frame()
            # cv2.imshow("Gripper is opening", current_frame)
            # cv2.waitKey(1)
        return
    elif key == glfw.KEY_N:
        print(robot.call("gripper_close"))
        gripper_state = False
        # for i in range(100):
        #     digit.set_intensity_rgb(15, 0, 0)
        #     current_frame = digit.get_frame()
            # cv2.imshow("Gripper is closing", current_frame)
            # cv2.waitKey(1)
        return
    elif key == glfw.KEY_ESCAPE:
        print(robot.call("home_robot"))
    else:
        return  # No matching key

    # convert arrays to lists
    current_translation = current_translation.tolist()
    current_rotation = current_rotation.tolist()
    if np.all(np.abs(robot.call("get_joint_velocity")["joint_velocity"]) < 0.002):
        print(robot.call("set_cartesian_position", {
            "position": current_translation,
            "orientation": current_rotation
        }))
    else:
        print("Robot is still moving, please wait for it to stop before sending new commands.")

def initialize_glfw_window(width=1920, height=1080, title="robot interactive sandbox"):
    print("Initializing GLFW window...")
    if not glfw.init():
        raise RuntimeError("GLFW initialization failed")
    print("creating GLFW window...")
    window = glfw.create_window(width, height, title, None, None)
    if not window:
        glfw.terminate()
        raise RuntimeError("GLFW window creation failed")
    print("GLFW window created successfully")
    glfw.make_context_current(window)
    glfw.set_key_callback(window, key_callback)
    glfw.set_mouse_button_callback(window, mouse_callback)

    return window


def initialize_texture():
    texture_id = glGenTextures(1)
    glBindTexture(GL_TEXTURE_2D, texture_id)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
    return texture_id


def upload_image_to_texture(texture_id, image):
    flipped_image = cv2.flip(image, 0)
    height, width, _ = flipped_image.shape
    glBindTexture(GL_TEXTURE_2D, texture_id)
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, width, height, 0, GL_BGR, GL_UNSIGNED_BYTE, flipped_image)


def draw_texture_quad():
    glClear(GL_COLOR_BUFFER_BIT)
    glEnable(GL_TEXTURE_2D)
    glBegin(GL_QUADS)
    glTexCoord2f(0.0, 0.0)
    glVertex2f(-1.0, -1.0)
    glTexCoord2f(1.0, 0.0)
    glVertex2f(1.0, -1.0)
    glTexCoord2f(1.0, 1.0)
    glVertex2f(1.0, 1.0)
    glTexCoord2f(0.0, 1.0)
    glVertex2f(-1.0, 1.0)
    glEnd()


def setup_pipeline():
    pipeline = Pipeline()
    config = Config()

    color_profile = pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR).get_default_video_stream_profile()
    depth_profile = pipeline.get_stream_profile_list(OBSensorType.DEPTH_SENSOR).get_default_video_stream_profile()

    config.enable_stream(color_profile)
    config.enable_stream(depth_profile)
    print("Color and depth streams enabled")
    pipeline.enable_frame_sync()
    print("Frame sync enabled")
    pipeline.start(config)
    print("Pipeline started")
    return pipeline


def process_frames(pipeline, align_filter):
    frames = pipeline.wait_for_frames(1000)

    while not frames:
        frames = pipeline.wait_for_frames(1000)
        if not frames:
            print("No frames received, retrying...")
            continue
    frames = align_filter.process(frames).as_frame_set()
    color_frame = frames.get_color_frame()
    depth_frame = frames.get_depth_frame()

    if not color_frame or not depth_frame:
        return None, None

    color_image = frame_to_bgr_image(color_frame)
    if color_image is None:
        return None, None

    depth_data = np.frombuffer(depth_frame.get_data(), dtype=np.uint16).reshape(
        (depth_frame.get_height(), depth_frame.get_width()))
    depth_data = depth_data.astype(np.float32) * depth_frame.get_depth_scale()
    depth_data = np.where((depth_data > MIN_DEPTH) & (depth_data < MAX_DEPTH), depth_data, 0)

    return color_image, depth_data

def signal_handler(sig, frame):
    print("\nCtrl+C detected! Performing cleanup...")
    # Add your custom cleanup code here
    #set guiding mode to true
    if robot is not None:
        robot.call("set_guiding_mode", True)
    # Save recordings
    print("Saving recordings...")
    np.savez_compressed("recordings.npz", **recordings)
    print("Cleanup finished. Exiting gracefully.")
    sys.exit(0)

def main():

    global robot, depth_data, digitone, digittwo, gripper_State
    gripper_state = True
    robot = RPCClient("http://172.29.4.15:8000/RPC2")
    pipeline = setup_pipeline()
    align_filter = AlignFilter(align_to_stream=OBStreamType.COLOR_STREAM)
    digitone = initialize_digit("D20866")
    digittwo = initialize_digit("D20955")
    for i in range(10):
        try:
            window = initialize_glfw_window()
            if window is None:
                print("Failed to create GLFW window. Retrying...")
                continue
            else:
                print("GLFW window created successfully.")
                break
        except Exception as e:
            print(f"Error initializing GLFW window: {e}")
    texture_id = initialize_texture()

    try:
        while not glfw.window_should_close(window):
            color_image, depth_data = process_frames(pipeline, align_filter)
            if color_image is None:
                continue

            upload_image_to_texture(texture_id, color_image)
            draw_texture_quad()

            glfw.swap_buffers(window)
            glfw.poll_events()
            
            # Continuous recording (5 lines added)
            recordings['metadata']['total_frames'] = len(recordings['timestamps'])
            filename = f"recording_{recordings['metadata']}.npz"
            recordings['timestamps'].append(time.time())
            recordings['robot_poses'].append(robot.call("get_pose_matrix")['pose_matrix'])
            recordings['gripper_widths'].append(robot.call("get_gripper_width")["gripper_width"])
            recordings['digit1_frames'].append(digitone.get_frame())
            recordings['digit2_frames'].append(digittwo.get_frame())
            recordings['color_images'].append(color_image)
            recordings['depth_data'].append(depth_data)
            recordings['gripper_state'].append(gripper_state)
            
            # Display digit frames
            cv2.imshow("Digit 1", recordings['digit1_frames'][-1])
            cv2.imshow("Digit 2", recordings['digit2_frames'][-1])
            cv2.waitKey(1)
    except KeyboardInterrupt:
        pass
    finally:
        pipeline.stop()
        glfw.terminate()
        cv2.destroyAllWindows()
        # Save recordings on exit
        if not recordings:
            print("No recordings to save.")
        else:
            print("Saving recordings...")
            np.savez_compressed(filename, **recordings)

if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal_handler)
    main()