import sys
import time
import numpy as np
import cv2
import cv2.aruco as aruco
from scipy.spatial.transform import Rotation as R
from rcsss.envs.factories import default_realsense

FONT = cv2.FONT_HERSHEY_SIMPLEX
import logging
import os

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)
logger.addHandler(logging.StreamHandler())

# Semantics
CAMERA_INTRINSICS = {"camera_matrix": 0, "dist_coeffs": 1}

class ArucoDetector:
    def __init__(
        self,
        camera_name,
        camera_set,
        marker_size,
        marker_dict,
        marker_id,
        camera_dict,
        visualize=True,
    ):
        self.camera_set = camera_set
        self.camera_name = camera_name
        self.marker_size = marker_size
        self.visualize = visualize
        self.camera_matrix = self.camera_set.get_device_intrinsics(camera_dict)[
            CAMERA_INTRINSICS["camera_matrix"]
        ][camera_name]["color"]
        self.dist_coeffs = self.camera_set.get_device_intrinsics(camera_dict)[
            CAMERA_INTRINSICS["dist_coeffs"]
        ][camera_name]["color"]
        self.marker_dict = (
            eval(marker_dict) if isinstance(marker_dict, str) else marker_dict
        )
        self.marker_id = marker_id

    def detect_markers(self, rgb):
        gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
        # set aruco dictionary size depending on the physical aruco marker selected
        aruco_dict = aruco.getPredefinedDictionary(self.marker_dict)
        # detector parameters can be set here
        parameters = aruco.DetectorParameters()
        parameters.adaptiveThreshConstant = 10
        parameters.cornerRefinementMethod = aruco.CORNER_REFINE_CONTOUR
        detector = aruco.ArucoDetector(aruco_dict, parameters)
        corners, ids, _ = detector.detectMarkers(gray)
        if ids is None:
            return {}
        return {_id[0]: [_corners] for _id, _corners in zip(ids, corners)}

    def estimate_pose(self, rgb=None, marker_id=None):
        if marker_id is None:
            marker_id = self.marker_id
        if rgb is None:
            rgb = self.camera_set.get_latest_frames().frames[self.camera_name].camera.color.data
        detected_markers = self.detect_markers(rgb)

        if len(detected_markers) == 0 or marker_id not in detected_markers:
            print("no marker detected")
            # code to show 'No Ids' when no markers are found
            if self.visualize:
                rgb_show = cv2.UMat(rgb[:, :, ::-1])
                cv2.putText(
                    rgb_show, "No Ids", (0, 64), FONT, 1, (0, 255, 0), 2, cv2.LINE_AA
                )
                cv2.imshow("current image", rgb[:, :, ::-1])
                cv2.waitKey(1)

            return None

        corners = detected_markers[marker_id]
        # estimate pose of each marker and return the values
        dist_coeffs = self.dist_coeffs
        objPoints = np.zeros((4, 1, 3), dtype=np.float32)
        objPoints[0] = [-self.marker_size / 2, self.marker_size / 2, 0]
        objPoints[1] = [self.marker_size / 2, self.marker_size / 2, 0]
        objPoints[2] = [self.marker_size / 2, -self.marker_size / 2, 0]
        objPoints[3] = [-self.marker_size / 2, -self.marker_size / 2, 0]
        nMarkers = len(corners)
        rvecs = []
        tvecs = []

        # Calculate pose for each marker
        for i in range(nMarkers):
            _, rvec, tvec = cv2.solvePnP(
                objPoints, np.asarray(corners[i]), self.camera_matrix, dist_coeffs
            )
            rvecs.append(rvec)
            tvecs.append(tvec)
        # (rvec-tvec).any() # get rid of that nasty numpy value array error

        if self.visualize:
            # draw axis for the aruco markers
            rgb = cv2.UMat(rgb[:, :, ::-1])
            for rvec, tvec in zip(rvecs, tvecs):
                rvec = np.asarray(rvec, dtype=np.float64).reshape(3, 1)
                tvec = np.asarray(tvec, dtype=np.float64).reshape(3, 1)
                cv2.drawFrameAxes(
                    rgb, self.camera_matrix, dist_coeffs, rvec, tvec, 0.05, 2
                )

            aruco.drawDetectedMarkers(rgb, corners)
            cv2.putText(
                rgb, f"Id: {marker_id}", (0, 64), FONT, 1, (0, 255, 0), 2, cv2.LINE_AA
            )
            print(f"marker detected with marker_id {marker_id}")
            rgb = cv2.UMat.get(rgb)  # from u mat to numpy array
            print(
                "Press any key but q to continue after checking the image, q then ctrl+c to exit"
            )
            cv2.imshow("current image", rgb)
            if cv2.waitKey(0) == ord("q"):
                cv2.destroyAllWindows()
                sys.exit()
            else:
                pass

        r = R.from_rotvec(rvec.reshape(3))
        T_cam_marker = np.eye(4)
        T_cam_marker[:3, 3] = tvec.reshape(3)
        T_cam_marker[:3, :3] = r.as_matrix()
        return T_cam_marker


if __name__ == "__main__":
    # cameras = {camera_name:camera_serial}
    camera_dict = {
        "bird-eye": "243522070364",
        # "wrist-one": "244222071045",
        "wrist-two": "243522070385",
    }
    camera_set = default_realsense(camera_dict)
    camera_set.start()
    logger.info(camera_set.camera_names)
    logger.info(camera_set.get_depth_shape())

    for j in range(10):  # loop through the cameras 10 times
        # loop through all the cameras
        for i, camera_name in enumerate(camera_dict.keys()):
            for marker_id in range(1, 7):
                camera_set.wait_for_frames()  # wait for frames to be available
                marker_detector = ArucoDetector(
                    camera_set=camera_set,
                    marker_size=0.06,
                    marker_dict="aruco.DICT_4X4_250",
                    marker_id=marker_id,
                    camera_dict=camera_dict,
                    camera_name=camera_name,
                    visualize=True,
                )  # create an instance of the aruco detector
                pose = marker_detector.estimate_pose()  # estimate pose of the marker
                if pose is not None:
                    logger.info(f"pose of {camera_name} is {pose}")
                    logger.info(f"inverse pose of {camera_name} is {np.linalg.inv(pose)}")
                    repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                    file = open(
                        f"{repo_dir}/calibration/marker_pose_{camera_name}_{j}_{marker_id}.txt", "w"
                    )
                    file.write(str(pose))
                    file.close()
        logger.info("Press any key but q to continue to the next camera")
        if cv2.waitKey(0) == ord("q"):  # press q to exit
            camera_set.stop()
            break
        else:
            continue
