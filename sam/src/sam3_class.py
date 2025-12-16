#------------- check with ABdullah----------
import time
from typing import Dict, Any, Optional

import numpy as np
import cv2
from scipy.spatial.transform import Rotation as R


from notebook.inference import Inference


class SAM3DReconstructor:
    """
    Lightweight SAM3D wrapper for online pipelines.

    - Input: RGB image + binary mask (from SAM2)
    - Output: full SAM3D inference dictionary
    - Designed for per-frame updates
    """

    def __init__(
        self,
        pipeline_cfg_path: str,
        camera_name: str, 
        T_robot_camera: Optional[np.ndarray] = None,
        compile: bool = False,
        device: Optional[str] = None,
    ) -> None:
        """
        Args:
            pipeline_cfg_path: path to SAM3D pipeline.yaml
            device: optional device override ("cuda", "cpu")
        """
        self.sam3d = Inference(
            pipeline_cfg_path,
            compile=compile,
            device=device,
        )
        self.camera_name = camera_name
        self.T_robot_camera = T_robot_camera


        self.last_update_t: float = 0.0
        self.last_output: Optional[Dict[str, Any]] = None


    # Helpers optional, you can check the code and remove if not required.
    @staticmethod
    def _validate_inputs(rgb: np.ndarray, mask: np.ndarray) -> None:
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("RGB image must be HxWx3")

        if mask.ndim != 2:
            raise ValueError("Mask must be HxW")

        if rgb.shape[:2] != mask.shape:
            raise ValueError("RGB and mask resolution mismatch")

    @staticmethod
    def _to_binary_mask(mask: np.ndarray) -> np.ndarray:
        """
        Converts any mask format to strict boolean mask.
        """
        if mask.dtype == np.bool_:
            return mask
        return mask > 0
    
    @staticmethod
    def quat_t_to_homogeneous(
        quat: np.ndarray,
        translation: np.ndarray,
    ) -> np.ndarray:
        """
        Convert quaternion + translation to a 4x4 homogeneous transform.

        Args:
            quat: (4,) quaternion in (x, y, z, w) format
            translation: (3,) translation vector

        Returns:
            T: (4,4) homogeneous transformation matrix
        """
        if quat.shape != (4,):
            raise ValueError("Quaternion must have shape (4,)")

        if translation.shape != (3,):
            raise ValueError("Translation must have shape (3,)")

        # Quaternion → rotation matrix
        R_mat = R.from_quat(quat).as_matrix()

        # Build homogeneous transform
        T = np.eye(4, dtype=np.float32)
        T[:3, :3] = R_mat
        T[:3, 3] = translation

        return T


    # API just like in object reconstructor class
    def update(
        self,
        rgb: np.ndarray,
        mask: np.ndarray,
        *,
        force_update: bool = True,
    ) -> Dict[str, Any]:
        """
        Run SAM3D inference on a single frame.

        Args:
            rgb: HxWx3 RGB image (uint8 or float)
            mask: HxW binary or grayscale mask
            force_update: kept for API compatibility (unused)

        Returns:
            Full SAM3D output dictionary
        """
        t0 = time.time()
        # Validate & preprocess
        self._validate_inputs(rgb, mask)
        mask_bin = self._to_binary_mask(mask) #optional as sam3D already does this

        # Run SAM3D
        sam_out: Dict[str, Any] = self.sam3d(
            image=rgb,
            mask=mask_bin,
        )
        quat = sam_out["rotation"]        # (4,)
        trans = sam_out["translation"]    # (3,)

        T = self.quat_t_to_homogeneous(quat, trans)
        # sam_out["T_object_camera"] = T  # (4,4) homogeneous transform   
        if self.T_robot_camera is not None:
            T_object_robot = self.T_robot_camera @ T
            sam_out["T_object_robot"] = T_object_robot

        # Attach timing metadata (non-invasive)
        sam_out["_meta"] = {
            "camera": self.camera_name,
            "processing_time": time.time() - t0,
            "timestamp": time.time(),
        }

        self.last_output = sam_out
        self.last_update_t = time.time()
        return sam_out

    def get_last_output(self) -> Optional[Dict[str, Any]]:
        return self.last_output

    def reset(self) -> None:
        """
        Clears cached output (SAM3D itself is stateless).
        """
        self.last_output = None
        self.last_update_t = 0.0
