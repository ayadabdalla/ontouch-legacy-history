#------------- check with ABdullah----------
import os
import time
from typing import Dict, Any, Optional
import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R
from sklearn import metrics
from .inference import Inference
from threeDPerception.utils import depth_color_mask_to_rgbd
import open3d as o3d
import torch
import matplotlib.pyplot as plt




class SAM3DReconstructor:
    """
    Lightweight SAM3D wrapper for online pipelines.

    - Input: RGB image + binary mask (from SAM2)
    - Output: full SAM3D inference dictionary
    - Designed for per-frame updates
    """

    def __init__(
        self,
        intrinsics: o3d.camera.PinholeCameraIntrinsic,
        pipeline_cfg_path: str,
        camera_name: str, 
        T_robot_camera: Optional[np.ndarray] = None,
        compile: bool = False,
        
        # device: Optional[str] = None,
    ) -> None:
        """
        Args:
            pipeline_cfg_path: path to SAM3D pipeline.yaml
            device: optional device override ("cuda", "cpu")
        """
        self.sam3d = Inference(
            pipeline_cfg_path,
            compile=compile,

            # device=device,
        )
        self.intr = intrinsics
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

# check with Abdullah
    # API just like in object reconstructor class

    #  def update(
    #     self,
    #     rgb: np.ndarray,
    #     mask: np.ndarray,
    #     *,
    #     force_update: bool = True,
    # ) -> Dict[str, Any]:
    #     """
    #     Run SAM3D inference on a single frame.

    #     Args:
    #         rgb: HxWx3 RGB image (uint8 or float)
    #         mask: HxW binary or grayscale mask
    #         force_update: kept for API compatibility (unused)

    #     Returns:
    #         Full SAM3D output dictionary
    #     """
    #     # t0 = time.time()
    #     # Validate & preprocess
    #     self._validate_inputs(rgb, mask)
    #     mask_bin = self._to_binary_mask(mask) #optional as sam3D already does this

    #     # Run SAM3D
    #     sam_out: Dict[str, Any] = self.sam3d(
    #         image=rgb,
    #         mask=mask_bin,
    #     )
    #     # quat = sam_out["rotation"]        # (4,)
    #     # trans = sam_out["translation"]    # (3,)

    #     # T = self.quat_t_to_homogeneous(quat, trans)
    #     # # sam_out["T_object_camera"] = T  # (4,4) homogeneous transform   
    #     # if self.T_robot_camera is not None:
    #     #     T_object_robot = self.T_robot_camera @ T
    #     #     sam_out["T_object_robot"] = T_object_robot

    #     # # Attach timing metadata (non-invasive)
    #     # sam_out["_meta"] = {
    #     #     "camera": self.camera_name,
    #     #     "processing_time": time.time() - t0,
    #     #     "timestamp": time.time(),
    #     # }

    #     self.last_output = sam_out
    #     # self.last_update_t = time.time()
    #     return sam_out
    def update(
        self,
        *,
        color: np.ndarray,
        mask: np.ndarray,
        depth: np.ndarray,
        depth_scale: float = 1000.0,
        depth_trunc: float = 3.0,
        frame_idx: int = 0,        # add this or use self.frame_idx
    ) -> Dict[str, Any]:
        """
        Run SAM3D inference on a single frame.
        """
        self._validate_inputs(color, mask)
        mask_bin = self._to_binary_mask(mask).astype(bool)
        H, W = depth.shape

        # ---------- 1) SAVE RAW DEPTH (INPUT) ----------
        os.makedirs("debug_depth_raw", exist_ok=True)
        depth_m = depth.astype(np.float32) / float(depth_scale)
        depth_m[~np.isfinite(depth_m)] = 0.0
        raw_norm = cv2.normalize(depth_m, None, 0, 255, cv2.NORM_MINMAX)
        raw_norm = raw_norm.astype(np.uint8)
        cv2.imwrite(f"debug_depth_raw/depth_raw_{frame_idx:06d}.png", raw_norm)

        # Intrinsics
        # print( self.intr)
        fx, fy = self.intr.get_focal_length()
        cx, cy = self.intr.get_principal_point()
        print(fx, fy, cx, cy)
        # fx = self.intr['fx']
        # fy = self.intr['fy']
        # cx = self.intr['ppx']
        # cy = self.intr['ppy']

        # Depth → meters
        z = depth.astype(np.float32) / float(depth_scale)
        z[~np.isfinite(z)] = 0.0
        z[z <= 0.0] = 0.0

        if depth_trunc is not None:
            z[z > depth_trunc] = depth_trunc

        # Light hole filling
        for _ in range(4):
            invalid = z == 0
            if not invalid.any():
                break
            sumv = np.zeros_like(z)
            cntv = np.zeros_like(z, dtype=np.uint16)
            # up
            v = z.copy()
            v[1:] = z[:-1]
            m = np.zeros_like(invalid, dtype=bool)
            m[1:] = ~invalid[:-1]
            sumv[m] += v[m]
            cntv[m] += 1
            # down
            v = z.copy()
            v[:-1] = z[1:]
            m = np.zeros_like(invalid, dtype=bool)
            m[:-1] = ~invalid[1:]
            sumv[m] += v[m]
            cntv[m] += 1
            # left
            v = z.copy()
            v[:, 1:] = z[:, :-1]
            m = np.zeros_like(invalid, dtype=bool)
            m[:, 1:] = ~invalid[:, :-1]
            sumv[m] += v[m]
            cntv[m] += 1
            # right
            v = z.copy()
            v[:, :-1] = z[:, 1:]
            m = np.zeros_like(invalid, dtype=bool)
            m[:, :-1] = ~invalid[:, 1:]
            sumv[m] += v[m]
            cntv[m] += 1

            can_fill = invalid & (cntv > 0)
            z[can_fill] = sumv[can_fill] / cntv[can_fill]

        # Visualization ----------
        os.makedirs("debug_depth_processed", exist_ok=True)
        z_vis = z.copy()
        z_vis[~np.isfinite(z_vis)] = 0.0
        proc_norm = cv2.normalize(z_vis, None, 0, 255, cv2.NORM_MINMAX)
        proc_norm = proc_norm.astype(np.uint8)
        cv2.imwrite(f"debug_depth_processed/depth_proc_{frame_idx:06d}.png", proc_norm)

        # Back-project ----------
        u, v = np.meshgrid(np.arange(W), np.arange(H))
        x = (u - cx) * z / fx
        y = (v - cy) * z / fy

        pointmap = np.stack([x, y, z], axis=-1)

        # Apply mask LAST
        pointmap[~mask_bin] = np.nan
        pointmap[z == 0] = np.nan

        pointmap = torch.from_numpy(pointmap).float()

        # SAM3D Inference
        sam_out: Dict[str, Any] = self.sam3d(
            image=color,
            mask=mask_bin,
            seed=0,
            pointmap=pointmap,
        )

        self.last_output = sam_out
        return sam_out

    def get_last_output(self) -> Optional[Dict[str, Any]]:
        return self.last_output

    def reset(self) -> None:
        """
        Clears cached output (SAM3D itself is stateless).
        """
        self.last_output = None
        self.last_update_t = 0.0
