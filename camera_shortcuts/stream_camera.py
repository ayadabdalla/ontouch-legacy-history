# double click ctrl+c to stop the camera streaming
import time
import logging
import cv2
from rcsss.envs.factories import (
    default_realsense,
)

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)
logger.addHandler(logging.StreamHandler())

all_cameras = {
    "bird-eye": "243522070364",
    # "wrist": "244222071045",
    "wrist_2": "243522070385"
}
camera_set = default_realsense(all_cameras)
# all_cameras={"D405": "218622278131"}
# camera_set = default_realsense(all_cameras)
camera_set.start()
print(camera_set.camera_names)
print(camera_set.get_depth_shape())
time.sleep(1)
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
