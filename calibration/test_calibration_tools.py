import os
import numpy as np
from calibration.calibration_utils import compute_fixed_extrinsics, compute_wrist_camera_extrinsics
from utils.transformations import rt2hom
import logging

# Logging
## Create a logger
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)
## activate the logger
logger.addHandler(logging.StreamHandler())
## Create a file handler and set the log level
file_handler = logging.FileHandler("calibration.log")
file_handler.setLevel(logging.DEBUG)
## Create a formatter and add it to the file handler
formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
file_handler.setFormatter(formatter)
## Add the file handler to the logger
logger.addHandler(file_handler)


# Get the 4x4 matrix
if __name__ == "__main__":
    # camera_to_ee = compute_wrist_camera_extrinsics("wrist")
    world_to_camera = compute_fixed_extrinsics("bird-eye")
    wcamera_to_ee_two = compute_wrist_camera_extrinsics("wrist-two", wrist_id=2)
    wcamera_to_ee = compute_wrist_camera_extrinsics("wrist-one")
    logger.debug("world to camera bird-eye: %s", world_to_camera)
    logger.debug("wrist camera to ee: %s", wcamera_to_ee)
    logger.debug("wrist camera to ee two: %s", wcamera_to_ee_two)