import time
import numpy as np
import cv2
import cv2.aruco as aruco
from scipy.spatial.transform import Rotation as R
from rcsss.envs.factories import default_realsense

FONT = cv2.FONT_HERSHEY_SIMPLEX
# camera_name = "bird-eye"
# camera_serial = "243522070364"
# camera_dict = {"bird-eye":"243522070364"}

# camera_name = 'wrist'
# camera_serial = '244222071045'
# camera_dict = {"wrist":"244222071045"}
camera_dict = {
    "bird-eye": "243522070364",
    "wrist": "244222071045",
    "wrist_2": "243522070385"
}

class ArucoDetector:
    def __init__(self,
                 cam,
                 marker_size,
                 marker_dict,
                 marker_id,
                 camera_dict,
                 camera_name,
                 visualize=True):
        self.cam = cam
        self.marker_size = marker_size
        self.visualize = visualize
        self.camera_matrix = self.cam.get_device_intrinsics(camera_dict)[camera_name]['color']
        self.marker_dict = eval(marker_dict) if isinstance(marker_dict, str) else marker_dict
        self.marker_id = marker_id

    def detect_markers(self, rgb):
        gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
        # set aruco dictionary size depending on the physical aruco marker selected
        aruco_dict = aruco.getPredefinedDictionary(self.marker_dict)
        # detector parameters can be set here
        parameters = aruco.DetectorParameters()
        parameters.adaptiveThreshConstant = 10
        parameters.cornerRefinementMethod = aruco.CORNER_REFINE_CONTOUR
        detector = aruco.ArucoDetector(aruco_dict,parameters)
        corners, ids, _ = detector.detectMarkers(gray)
        if ids is None:
            return {}
        return {_id[0]:  [_corners] for _id, _corners in zip(ids, corners)}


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
                rgb_show = cv2.UMat(rgb[:, :, ::-1])
                cv2.putText(rgb_show, "No Ids", (0, 64), FONT, 1, (0, 255, 0), 2, cv2.LINE_AA)
                cv2.imshow("current image", rgb[:, :, ::-1])
                cv2.waitKey(1)

            return None

        corners = detected_markers[marker_id]
        # estimate pose of each marker and return the values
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
            rgb = cv2.UMat(rgb[:, :, ::-1])
            for rvec, tvec in zip(rvecs, tvecs):
                rvec = np.asarray(rvec, dtype=np.float64).reshape(3, 1)
                tvec = np.asarray(tvec, dtype=np.float64).reshape(3, 1)
                cv2.drawFrameAxes(rgb, self.camera_matrix, dist_coeffs, rvec, tvec, 0.14,2)

            aruco.drawDetectedMarkers(rgb, corners)
            cv2.putText(rgb, f"Id: {marker_id}" , (0, 64), FONT, 1, (0, 255, 0), 2, cv2.LINE_AA)
            print(f"marker detected with marker_id {marker_id}")
            rgb = cv2.UMat.get(rgb) # from u mat to numpy array
            print("Press any key to continue after checking the image")
            cv2.imshow("current image", rgb)
            cv2.waitKey(0)

        r = R.from_rotvec(rvec.reshape(3))
        T_cam_marker = np.eye(4)
        T_cam_marker[:3, 3] = tvec.reshape(3)
        T_cam_marker[:3, :3] = r.as_matrix()
        return T_cam_marker
    
if __name__ == "__main__":
    # cameras = {camera_name:camera_serial}
    cameras = {
    "bird-eye": "243522070364",
    "wrist": "244222071045",
    "wrist_2": "243522070385"
    }
    camera_set = default_realsense(cameras)
    camera_set.start()
    print(camera_set.camera_names)
    print(camera_set.get_depth_shape())

    while True:
        for i,camera_name in enumerate(cameras.keys()):
          # store the pose in a file if it is not None
            camera_set.wait_for_frames()
            marker_detector = ArucoDetector(cam=camera_set, marker_size=0.14, marker_dict="aruco.DICT_4X4_250", marker_id=1,
                                            camera_dict=camera_dict, camera_name=camera_name, visualize=True)
            pose = marker_detector.estimate_pose()
            print(pose,f'pose of {camera_name}')
            print(np.linalg.inv(pose),f'inverse pose of {camera_name}')
            if pose is not None:
                file = open(f"marker_pose_{camera_name}_{i}.txt", "w")
                file.write(str(pose))
                file.close()
                print(f"pose written to file marker_pose_{camera_name}_{i}.txt")
        key = cv2.waitKey(1)
        if key == ord('q'):
            camera_set.stop()
            break
    # camera_set.stop()

        # if pose is not None:
        #     file = open(f"marker_pose_{camera_name}.txt", "w")
        #     file.write(str(pose))
        #     file.close()
        #     print(f"pose written to file marker_pose_{camera_name}.txt")
        #     break