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

# all_cameras = {
#     "D435_0": "243522070364",
#     "D435_1": "244222071045",
#     "D435_2": "243522070385"
#     "D405": "218622278131"
# }
rs_d435={"D435": "244222071045"}
rs_d405 = {"D405": "218622278131"}
camera_set = default_realsense(rs_d435)
camera_set.start()
camera_set2 = default_realsense(rs_d405)
camera_set2.resolution_width = 640 # 1920x1080 is the max resolution for D435
camera_set2.resolution_height = 480
camera_set2.start()
print(camera_set.camera_names)
print(camera_set.get_depth_shape())
time.sleep(1)
camera_set.wait_for_frames()
while True:
    for camera_name in rs_d435.keys():
        camera_set.wait_for_frames()
        frameset=camera_set.get_latest_frames()
        depth = frameset.frames[camera_name].camera.depth.data
        color = frameset.frames[camera_name].camera.color.data
        cv2.imshow("depth435", depth)
        cv2.imshow("color435", color)
        cv2.waitKey(0)
        if cv2.waitKey(1) != -1:
            break
        save_images = input("Do you want to save the images? (y/n): ")
        if save_images.lower() == 'y':
            # convert to rgb
            color = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
            # save image
            cv2.imwrite(f"{camera_name}_color.png", color)
            print("Images saved.")
        else:
            print("Images not saved.")
    for camera_name in rs_d405.keys():
        frameset=camera_set2.get_latest_frames()
        depth_be = frameset.frames[camera_name].camera.depth.data
        color_be = frameset.frames[camera_name].camera.color.data
        print(camera_set2.get_device_intrinsics(rs_d405))
        camera_set2.wait_for_frames()
        cv2.imshow("depth", depth_be)
        cv2.imshow("color", color_be)
        cv2.waitKey(0)
        if cv2.waitKey(1) != -1:
            break
        save_images = input("Do you want to save the images? (y/n): ")
        if save_images.lower() == 'y':
            cv2.imwrite(f"{camera_name}_color.png", color)
            print("Images saved.")
        else:
            print("Images not saved.")
