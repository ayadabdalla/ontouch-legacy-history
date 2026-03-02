"""
gen_touched_depth_patch_real_to_sim.py

Replays real robot recordings in MuJoCo simulation to generate synthetic
RGB-D images of contact patches as seen by the DIGIT tactile sensor cameras
(cam_left_digit, cam_right_digit). For each recording the script loads the
real arm trajectory and the tracked object pose, drives the simulation
frame-by-frame, and renders the scene from the fingertip camera viewpoints.

-------------------------------------------------------------------------------
INPUTS
-------------------------------------------------------------------------------
Config file  (config/visual_patch_renderer.yaml):
    Parent_path          str   — root directory walked to find recordings
    EXTRACTED_DIR_PREFIX str   — prefix that identifies recording subdirs
    OUTPUT_DIR_NAME      str   — output subdir name; dirs with a non-empty
                                 output subdir are skipped
  Paths:
    MJ_XML               str   — MuJoCo scene XML (see XML requirements below)
    OBJECT_BODY_NAME     str   — substring matched (case-insensitive) against
                                 body/mesh names in the XML to locate the object
    OBJECT_MESH_PATH     str   — .obj mesh substituted for the object body mesh
    OBJECT_SCALE_PATH    str   — optional .npz with key "scale" (3,); if absent
                                 the mesh is loaded at its original scale
    TRAJ_SUBPATH         str   — path relative to recording dir for joint traj
    RECON_SUBPATH        str   — path relative to recording dir for pose file
    TIMESTAMPS_SUBPATH   str   — path relative to recording root for timestamps

  Data / behaviour:
    RECON_KEYS           list  — camera keys to load poses for, e.g. ["orbbec"]
    ROLLOUT_POLICY       str   — "ALL_FULL": all keys must be fully valid to save
                                 "ANY_FULL": at least one key must be fully valid
    RENDER_W / RENDER_H  int   — render resolution (pixels)
    GRIPPER_MIN/MAX_WIDTH_M float — gripper calibration limits (metres)
    GRIPPER_DEFAULT_CMD  float — fallback gripper command when no data present
    SAVE_EVERY           int   — stride: save every Nth frame (1 = all frames)
    N_SIM_STEPS          int   — MuJoCo steps per frame; needed for the gripper
                                 actuator to settle before rendering
    FALLBACK_FPS         float — assumed frame rate when no timestamps file found

Recording data  ({recording_dir} = each matched subdir under Parent_path):
    {recording_dir}/{TRAJ_SUBPATH}
        .npy, float, shape (T, 7) — robot arm joint positions in degrees or
        radians (auto-detected and converted); T = trajectory length.

    {recording_dir}/{RECON_SUBPATH}
        .npz from the offline ICP pose tracker. Expected keys:
            T_robot_from_cad  (N,4,4) float — object pose in robot/world frame
                              (preferred; used when present)
            T_camera_from_cad (N,4,4) float — object pose in camera frame
                              (fallback when T_robot_from_cad is absent;
                               treated as world frame — no transformation applied)
            frame_idx         (N,)    int   — original frame indices (may be sparse)
            icp_fitness       (N,)    float — ICP fitness score per frame
        Frames missing from the sparse index get a None pose and are filled with
        a zero-position identity-quaternion dummy; their "success" flag is False.

    NOTE on coordinate frame: no camera-to-world transformation is applied by
    this script. The offline tracker is expected to output poses already in the
    robot/world frame via T_robot_from_cad.

    {recording_root}/{TIMESTAMPS_SUBPATH}  [optional]
        .npy, float, shape (T,) — wall-clock timestamps in seconds aligned to
        the reconstructor frames. When absent, synthetic timestamps at
        FALLBACK_FPS are used.

    {recording_root}/gripper_*   [optional, auto-discovered]
        .npy, float, shape (G,) — gripper width commands in metres. When absent
        the gripper is held at GRIPPER_DEFAULT_CMD throughout.

-------------------------------------------------------------------------------
MUJOCO XML REQUIREMENTS
-------------------------------------------------------------------------------
The scene XML (MJ_XML) must contain at minimum:
    - FR3 arm joints: 7 joints with names detectable by choose_arm_mapping()
      (e.g. names matching "fr3_joint*")
    - Gripper actuator: one actuator detectable by find_gripper_actuator()
    - Object body: a body or geom whose name contains OBJECT_BODY_NAME
      (case-insensitive), controlled either via a mocap body or a free joint
    - Fingertip cameras: two MuJoCo cameras named "cam_left_digit" and
      "cam_right_digit", physically attached to the left and right DIGIT
      sensor fingertips respectively

-------------------------------------------------------------------------------
OUTPUTS   ({recording_root}/{OUTPUT_DIR_NAME}/)
-------------------------------------------------------------------------------
    {cam_name}_{frame_idx:06d}.png
        uint8 RGB render (H × W × 3) from each DIGIT fingertip camera.

    {cam_name}_{frame_idx:06d}_depth.png
        uint16 depth render (H × W), values in millimetres, from each camera.

    manifest.npz
        Index of all saved frames; arrays are aligned (same length N):
            frame_idx    int32   (N,) — sequential counter of saved frames
            recon_index  int32   (N,) — index into the pose tracker sequence
            timestamp_s  float64 (N,) — per-frame timestamp in seconds
            pose_source  str     (N,) — which RECON_KEY supplied the chosen pose
            fitness      float32 (N,) — ICP fitness (NaN when unavailable)
            pose_success bool    (N,) — whether the tracker reported success
            rgb_{cam}    object  (N,) — absolute paths to RGB images per camera
            depth_{cam}  object  (N,) — absolute paths to depth images per camera
"""
import os
import time
import logging
import numpy as np
from mujoco.viewer import launch_passive
import imageio.v2 as iio
from depth_patch_renderer_session.depth_patch_utils.math_renderer_utils import maybe_deg2rad
from depth_patch_renderer_session.depth_patch_utils.robot_renderer_utils import ensure_Tx7
from depth_patch_renderer_session.depth_patch_utils.gripper_renderer_utils import load_gripper_width_series
from depth_patch_renderer_session.depth_patch_utils.camera_3d_pose_renderer_utils import best_pose_by_fitness, load_offline_tracker_poses, series_is_fully_valid
from depth_patch_renderer_session.depth_patch_utils.file_readers_utils import recording_root_from_traj
from depth_patch_renderer_session.depth_patch_utils import DepthPatchRenderer
from omegaconf import OmegaConf

logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')
# ------------------ config ------------------
CFG_PATH = "config/visual_patch_renderer.yaml"
cfg = OmegaConf.load(CFG_PATH)
# ------------------ main ------------------
def main():
    # Load model from file path (no inline XML)
    collection_dir = cfg.Parent_path
    extracted_dirs = []
    for root, dirs, _ in os.walk(collection_dir):
        for subdir in dirs:
            if subdir.startswith(cfg.EXTRACTED_DIR_PREFIX):
                extracted_folder_path = os.path.join(root, subdir)
                existing_output_dir = os.path.join(extracted_folder_path, cfg.OUTPUT_DIR_NAME)
                if os.path.isdir(existing_output_dir) and os.listdir(existing_output_dir):
                    continue
                extracted_dirs.append(extracted_folder_path)

    extracted_dirs.sort()
    for recording_dir in extracted_dirs:
        cfg.TRAJ_PATH = os.path.join(recording_dir, cfg.TRAJ_SUBPATH)
        cfg.RECON_PATH = os.path.join(recording_dir, cfg.RECON_SUBPATH)

        # Initialize reusable depth patch renderer
        depth_renderer = DepthPatchRenderer(
            scene_xml_path=cfg.MJ_XML,
            render_width=cfg.RENDER_W,
            render_height=cfg.RENDER_H,
            gripper_min_width_m=cfg.GRIPPER_MIN_WIDTH_M,
            gripper_max_width_m=cfg.GRIPPER_MAX_WIDTH_M,
            gripper_default_cmd=cfg.GRIPPER_DEFAULT_CMD,
            object_mesh_path=cfg.OBJECT_MESH_PATH,
            object_scale_path=cfg.get("OBJECT_SCALE_PATH", None),
            object_body_name=cfg.OBJECT_BODY_NAME,
        )

        # Load arm trajectory
        logging.info("Loading trajectory: %s", cfg.TRAJ_PATH)
        joint_traj = maybe_deg2rad(ensure_Tx7(np.load(cfg.TRAJ_PATH)))
        n_traj_frames = joint_traj.shape[0]

        # Load gripper widths
        widths = load_gripper_width_series(cfg.TRAJ_PATH)
        n_gripper_frames = len(widths) if widths is not None else 0

        # Load reconstructor poses (optional strawberry)
        RECON_KEYS = list(getattr(cfg, "RECON_KEYS", ["orbbec"]))
        ROLLOUT_POLICY = str(getattr(cfg, "ROLLOUT_POLICY", "ALL_FULL")).upper()

        logging.info("Loading reconstructor poses: %s", cfg.RECON_PATH)
        poses_by_key, n_recon_frames = load_offline_tracker_poses(cfg.RECON_PATH, RECON_KEYS)

        # Fill None poses with dummy values so saving is never blocked by missing frames
        dummy_pos = np.zeros(3)
        dummy_quat = np.array([1., 0., 0., 0.])  # identity quaternion (wxyz)
        for key in RECON_KEYS:
            poses_by_key[key] = [
                (p if p is not None else dummy_pos,
                 q if q is not None else dummy_quat,
                 f, {**m, "success": False} if p is None else m)
                for (p, q, f, m) in poses_by_key[key]
            ]

        # Set up output folder
        out_dir = os.path.join(recording_root_from_traj(cfg.TRAJ_PATH), cfg.OUTPUT_DIR_NAME)
        os.makedirs(out_dir, exist_ok=True)

        # Get camera names from renderer
        cam_names = depth_renderer.get_camera_names()

        # Initialize manifest buffers (for .npz)
        manifest = {
            "frame_idx": [],
            "recon_index": [],
            "timestamp_s": [],
            "pose_source": [],
            "fitness": [],
            "pose_success": [],
            "rgb_paths": {name: [] for name in cam_names},
            "depth_paths": {name: [] for name in cam_names},
        }

        # load timestamps if available
        TIMESTAMPS_PATH = os.path.join(recording_root_from_traj(cfg.TRAJ_PATH), cfg.TIMESTAMPS_SUBPATH)
        frame_dt = None
        timestamps = None  # ensure defined even if timestamps not found
        if TIMESTAMPS_PATH and os.path.isfile(TIMESTAMPS_PATH):
            logging.info("Loading timestamps: %s", TIMESTAMPS_PATH)
            timestamps = np.load(TIMESTAMPS_PATH)
            if len(timestamps) >= 2:
                timestamp_diffs = np.diff(timestamps)
                median_dt = np.median(timestamp_diffs)
                if median_dt > 1e-6:
                    frame_dt = float(median_dt)
                    logging.info("Using timestamps with median Δt = %.6f s (%.3f Hz).", frame_dt, 1.0/frame_dt)
                else:
                    logging.error("Timestamps appear constant; falling back to 30 Hz.")
            else:
                logging.error("Not enough timestamps, size=%d; falling back to 30 Hz.", len(timestamps))
        else:
            logging.error("No timestamps found, file: %s; falling back to 30 Hz.", TIMESTAMPS_PATH)

        if frame_dt is None:
            frame_dt = 1.0 / cfg.FALLBACK_FPS
            logging.info("Frame Δt fallback: %.6f s (%.3f Hz).", frame_dt, cfg.FALLBACK_FPS)

        # ---- rollout -> saving toggle ----
        if ROLLOUT_POLICY == "ANY_FULL":
            rollout_ready = any(series_is_fully_valid(poses_by_key[key]) for key in RECON_KEYS)
        else:
            if ROLLOUT_POLICY != "ALL_FULL":
                logging.warning("Unknown ROLLOUT_POLICY=%r; defaulting to ALL_FULL.", ROLLOUT_POLICY)
            rollout_ready = all(series_is_fully_valid(poses_by_key[key]) for key in RECON_KEYS)

        saving_enabled = bool(rollout_ready)
        logging.info("Rollout policy=%s | saving_enabled=%s", ROLLOUT_POLICY, saving_enabled)

        # ----- frame loop -----
        frame_idx = 0
        save_every = int(cfg.get("SAVE_EVERY", 1))

        with launch_passive(depth_renderer.model, depth_renderer.data) as viewer:
            traj_idx = -1
            gripper_idx = -1
            recon_idx = -1  # reconstructor index
            last_log = time.time()

            while viewer.is_running():
                traj_idx = (traj_idx + 1) % n_traj_frames
                if n_gripper_frames > 0: gripper_idx = (gripper_idx + 1) % n_gripper_frames
                if n_recon_frames > 0:
                    recon_idx = (recon_idx + 1) % n_recon_frames

                # --- Decide pose for this frame ---
                chosen_key, sel_pos, sel_quat, sel_fitness, sel_meta = (None, None, None, None, {})
                if n_recon_frames > 0:
                    chosen_key, sel_pos, sel_quat, sel_fitness, sel_meta = best_pose_by_fitness(poses_by_key, RECON_KEYS, recon_idx)

                pose_source  = chosen_key or ""
                fitness_val  = float(sel_fitness) if (sel_fitness is not None and np.isfinite(sel_fitness)) else np.nan
                pose_success = bool(sel_meta.get("success", False))

                # Prepare object pose tuple
                object_pose = None
                if saving_enabled and sel_pos is not None and sel_quat is not None:
                    object_pose = (sel_pos, sel_quat)

                # Get gripper width for this frame
                gripper_width = float(widths[gripper_idx]) if widths is not None and n_gripper_frames > 0 else None

                # Use the reusable renderer to render the frame
                render_output = depth_renderer.render_frame(
                    object_pose=object_pose,
                    robot_qpos=joint_traj[traj_idx],
                    gripper_width=gripper_width,
                    n_sim_steps=int(cfg.N_SIM_STEPS),
                )

                # Save images and append manifest entry
                if saving_enabled and (frame_idx % save_every == 0):
                    cam_rgb_paths = {}
                    cam_depth_paths = {}
                    for cam_name in cam_names:
                        rgb_path   = os.path.join(out_dir, f"{cam_name}_{frame_idx:06d}.png")
                        depth_path = os.path.join(out_dir, f"{cam_name}_{frame_idx:06d}_depth.png")
                        iio.imwrite(rgb_path, render_output.rgb[cam_name])
                        iio.imwrite(depth_path, render_output.depth_mm[cam_name])
                        cam_rgb_paths[cam_name] = rgb_path
                        cam_depth_paths[cam_name] = depth_path

                    # Timestamp: prefer sensor ts if available, else synthetic from frame_dt
                    if timestamps is not None and n_recon_frames > 0 and 0 <= recon_idx < len(timestamps):
                        timestamp = float(timestamps[recon_idx])
                    else:
                        timestamp = float(traj_idx) * frame_dt

                    manifest["frame_idx"].append(frame_idx)
                    manifest["recon_index"].append(recon_idx if n_recon_frames > 0 else -1)
                    manifest["timestamp_s"].append(timestamp)
                    manifest["pose_source"].append(pose_source)
                    manifest["fitness"].append(fitness_val)
                    manifest["pose_success"].append(pose_success)
                    for cam_name in cam_names:
                        manifest["rgb_paths"][cam_name].append(cam_rgb_paths.get(cam_name, ""))
                        manifest["depth_paths"][cam_name].append(cam_depth_paths.get(cam_name, ""))

                    frame_idx += 1

                viewer.sync()

                now = time.time()
                if now - last_log > 1.0:
                    last_log = now
                    logging.info(
                        "frame %d/%d | q=%+.3f | grip=%.1f | pose_from=%s | fitness=%s | success=%s | saving=%s",
                        frame_idx, n_traj_frames,
                        float(joint_traj[traj_idx, 0]),
                        float(depth_renderer.data.ctrl[depth_renderer.act_id]) if depth_renderer.act_id is not None else float('nan'),
                        pose_source or "None",
                        None if not np.isfinite(fitness_val) else fitness_val,
                        pose_success,
                        saving_enabled
                    )
                if traj_idx == n_traj_frames - 1:
                    logging.info("End of trajectory reached.")
                    break  # end of while viewer.is_running()

        # ---- Write manifest to NPZ ----
        manifest_path = os.path.join(out_dir, "manifest.npz")

        manifest_arrays = {
            "frame_idx": np.array(manifest["frame_idx"], dtype=np.int32),
            "recon_index": np.array(manifest["recon_index"], dtype=np.int32),
            "timestamp_s": np.array(manifest["timestamp_s"], dtype=np.float64),
            "pose_source": np.array(manifest["pose_source"]),
            "fitness": np.array(manifest["fitness"], dtype=np.float32),
            "pose_success": np.array(manifest["pose_success"], dtype=bool),
        }
        # Add camera string arrays as object dtype
        for cam_name, paths in manifest["rgb_paths"].items():
            manifest_arrays[f"rgb_{cam_name}"] = np.array(paths, dtype=object)
        for cam_name, paths in manifest["depth_paths"].items():
            manifest_arrays[f"depth_{cam_name}"] = np.array(paths, dtype=object)

        np.savez_compressed(manifest_path, **manifest_arrays)
        logging.info("Saved manifest: %s (frames=%d)", manifest_path, len(manifest["frame_idx"]))

        # Clean up renderer
        depth_renderer.close()

if __name__ == "__main__":
    main()
