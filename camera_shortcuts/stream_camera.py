import logging
import cv2
from rcsss.envs.factories import (
    default_realsense,
)

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)
logger.addHandler(logging.StreamHandler())


# retrieve hardware cameraset and work with them
# camera_name="bird-eye"
# camera_name="wrist"
# # camera_name="wrist_2"
# # camera_serial="243522070364"
# camera_serial="244222071045"
# camera_serial="243522070385"

# cameras = {camera_name:camera_serial}
all_cameras = {
    "bird-eye": "243522070364",
    "wrist": "244222071045",
    "wrist_2": "243522070385"
}
camera_set = default_realsense(all_cameras)

camera_set.start()
print(camera_set.camera_names)
print(camera_set.get_depth_shape())
camera_set.wait_for_frames()
while True:
    for camera_name in all_cameras.keys():
        frameset=camera_set.get_latest_frames()
        depth_be = frameset.frames[camera_name].camera.depth.data
        color_be = frameset.frames[camera_name].camera.color.data
        camera_set.get_device_intrinsics(all_cameras)
        # keep streaming the frames
        while True:
            camera_set.wait_for_frames()
            frameset=camera_set.get_latest_frames()
            depth = frameset.frames[camera_name].camera.depth.data
            color = frameset.frames[camera_name].camera.color.data
            cv2.imshow("depth", depth)
            cv2.imshow("color", color)
            if cv2.waitKey(1) != -1:
                break
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break