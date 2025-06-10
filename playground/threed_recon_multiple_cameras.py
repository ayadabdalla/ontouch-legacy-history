rsd405_extrinsics_path = "/home/epon04yc/ontouch/calibration/data/realsense_opposite/robotbase_camera_transform_realsense_opposite_fr4.npy"
# rsd435_extrinsics_path = "/home/epon04yc/ontouch/calibration/data/realsense/robotbase_camera_transform_realsense_fr4.npy"
orbbec_femtobolt_path = "/home/epon04yc/ontouch/calibration/data/orbbec/robotbase_camera_transform_orbbec_fr4.npy"

from calibration.kalibr_detector import RealSenseCamera

rs_1 = RealSenseCamera()
rs_1.initialize_stream("244222071045")
print("rs_1", rs_1)

rs_2 = RealSenseCamera()
rs_2.initialize_stream("218622278131")
for i in range(10):
    try:
        image_1 = rs_1.get_image_from_stream()
        image_2 = rs_2.get_image_from_stream()
    except Exception as e:
        print(f"Error while getting images: {e}")
        continue

import cv2
cv2.imshow("rs_1", image_1)
cv2.imshow("rs_2", image_2)
cv2.waitKey(0)

rs_1.stop_stream()
rs_2.stop_stream()

