import numpy as np
import cv2
import cv2.aruco as aruco
from scipy.spatial.transform import Rotation as R
from rcsss.envs.factories import default_realsense

FONT = cv2.FONT_HERSHEY_SIMPLEX
camera_name = "bird-eye"
camera_serial = "243522070364"
camera_dict = {"bird-eye":"243522070364"}


class ArucoDetector:
    def __init__(self,
                 cam,
                 marker_size,
                 marker_dict,
                 marker_id,
                 visualize=True):
        self.cam = cam
        self.marker_size = marker_size
        self.visualize = visualize
        self.camera_matrix = self.cam.get_device_intrinsics(camera_dict)['bird-eye']['color']
        print(self.camera_matrix)
        self.marker_dict = eval(marker_dict) if isinstance(marker_dict, str) else marker_dict
        self.marker_id = marker_id
        # self.dist_coeffs = self.cam.get_dist_coeffs()

    def detect_markers(self, rgb):
        gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
        # set dictionary size depending on the aruco marker selected
        aruco_dict = aruco.getPredefinedDictionary(self.marker_dict)
        # detector parameters can be set here (List of detection parameters[3])
        parameters = aruco.DetectorParameters()
        parameters.adaptiveThreshConstant = 10
        parameters.cornerRefinementMethod = aruco.CORNER_REFINE_APRILTAG
        # lists of ids and the corners belonging to each marker_id
        detector = aruco.ArucoDetector(aruco_dict,parameters)
        corners, ids, rejectedImgPoints = detector.detectMarkers(gray)
        if ids is None:
            return {}
        return {_id[0]:  [_corners] for _id, _corners in zip(ids, corners)}

    def detect_all_markers(self):
        rgb = self.cam.get_latest_frames().frames[camera_name].camera.color.data
        detected_markers = self.detect_markers(rgb)
        if len(detected_markers) == 0:
            print("no marker detected")
            # code to show 'No Ids' when no markers are found

            cv2.putText(rgb, "No Ids", (0, 64), FONT, 1, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.imshow("win2", rgb[:, :, ::-1])
            cv2.waitKey(1)

            return False
        for _id, corners in detected_markers.items():
            # estimate pose of each marker and return the values
            # rvet and tvec-different from camera coefficients
            rvec, tvec, _ = aruco.estimatePoseSingleMarkers(corners, self.marker_size, self.camera_matrix, self.dist_coeffs)
            # (rvec-tvec).any() # get rid of that nasty numpy value array error

            # draw axis for the aruco markers
            aruco.drawAxis(rgb, self.camera_matrix, self.dist_coeffs, rvec[0], tvec[0], 0.1)

            # draw a square around the markers
            aruco.drawDetectedMarkers(rgb, corners)

        cv2.putText(rgb, f"Ids: {list(detected_markers.keys())}", (0, 64), FONT, 1, (0, 255, 0), 2, cv2.LINE_AA)
        print(f"marker detected with marker_ids {detected_markers.keys()}")
        #
        cv2.imshow("win2", rgb[:, :, ::-1])
        cv2.waitKey(1)

    def estimate_pose(self, rgb=None, marker_id=None):
        if marker_id is None:
            marker_id = self.marker_id
        if rgb is None:
            rgb= self.cam.get_latest_frames().frames[camera_name].camera.color.data
        detected_markers = self.detect_markers(rgb)

        if len(detected_markers) == 0 or marker_id not in detected_markers:
            print("no marker detected")
            # code to show 'No Ids' when no markers are found
            if self.visualize:
                cv2.putText(rgb, "No Ids", (0, 64), FONT, 1, (0, 255, 0), 2, cv2.LINE_AA)
                cv2.imshow("win2", rgb[:, :, ::-1])
                cv2.waitKey(1)

            return None

        corners = detected_markers[marker_id]
        # estimate pose of each marker and return the values
        # rvet and tvec-different from camera coefficients
        # dummy dist_coeffs
        dist_coeffs = np.zeros((4, 1))
        objPoints = np.zeros((4, 1, 3), dtype=np.float32)
        objPoints[0] = [-self.marker_size/2, self.marker_size/2, 0]
        objPoints[1] = [self.marker_size/2, self.marker_size/2, 0]
        objPoints[2] = [self.marker_size/2, -self.marker_size/2, 0]
        objPoints[3] = [-self.marker_size/2, -self.marker_size/2, 0]
        nMarkers = len(corners)
        rvecs = []
        tvecs = []
        
            # Calculate pose for each marker
        for i in range(nMarkers):
            _,rvec, tvec= cv2.solvePnP(objPoints, np.asarray(corners[i]), self.camera_matrix, dist_coeffs)
            rvecs.append(rvec)
            tvecs.append(tvec)
        # (rvec-tvec).any() # get rid of that nasty numpy value array error

        if self.visualize:
            # draw axis for the aruco markers
            rgb = cv2.UMat(rgb)
            for rvec, tvec in zip(rvecs, tvecs):
                rvec = np.asarray(rvec, dtype=np.float64).reshape(3, 1)
                tvec = np.asarray(tvec, dtype=np.float64).reshape(3, 1)
                cv2.drawFrameAxes(rgb, self.camera_matrix, dist_coeffs, rvec, tvec, 0.14,2)

            # draw a square around the markers
            aruco.drawDetectedMarkers(rgb, corners)

            cv2.putText(rgb, f"Id: {marker_id}" , (0, 64), FONT, 1, (0, 255, 0), 2, cv2.LINE_AA)
            print(f"marker detected with marker_id {marker_id}")
            # from u mat to numpy array
            rgb = cv2.UMat.get(rgb)
            cv2.imshow("win2", rgb[:, :, ::-1])
            cv2.waitKey()

        r = R.from_rotvec(rvec.reshape(3))
        T_cam_marker = np.eye(4)
        T_cam_marker[:3, 3] = tvec.reshape(3)
        T_cam_marker[:3, :3] = r.as_matrix()
        return T_cam_marker
    
if __name__ == "__main__":
    cameras = {"bird-eye":"243522070364"}
    camera_set = default_realsense(cameras)
    camera_set.start()
    print(camera_set.camera_names)
    print(camera_set.get_depth_shape())
    camera_set.wait_for_frames()
    marker_detector = ArucoDetector(cam=camera_set, marker_size=0.14, marker_dict="aruco.DICT_4X4_250", marker_id=1)
    camera_set.stop()
    while True:
        # store the pose in a file if it is not None
        pose = marker_detector.estimate_pose()
        if pose is not None:
            file = open("marker_pose.txt", "w")
            file.write(str(marker_detector.estimate_pose()))
            file.close()
            break