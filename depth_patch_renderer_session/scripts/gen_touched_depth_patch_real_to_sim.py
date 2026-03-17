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
Config file  (config/gen_touched_depth_patch_real_to_sim.yaml):
    Objects_parent_path  str   — root directory walked recursively to find all
                                 recording instances across multiple object types
                                 and object instances.  Any subdir whose name
                                 starts with EXTRACTED_DIR_PREFIX is processed.
    EXTRACTED_DIR_PREFIX str   — prefix that identifies recording subdirs
    OUTPUT_DIR_NAME      str   — output subdir name; dirs with a non-empty
                                 output subdir are skipped
  Paths:
    MJ_XML               str   — MuJoCo scene XML (see XML requirements below)
    OBJECT_BODY_NAME     str   — substring matched (case-insensitive) against
                                 body/mesh names in the XML to locate the object
    MESH_DIR_SUBPATH     str   — relative dir within each recording dir to search
                                 for a .obj mesh file (first match is used)
    SCALE_RELATIVE_SUBPATH str — optional relative path within recording dir to
                                 an .npz with key "scale" (3,); null to skip
    CAM_TO_ROBOT_PATH    str   — optional .npy (4×4) or .npz containing the
                                 camera-to-robot transform; applied only when
                                 T_robot_from_cad is absent from tracker output;
                                 null to skip
    TRAJ_SUBPATH         str   — path relative to recording dir for joint traj
    RECON_SUBPATH        str   — path relative to recording dir for the pose files
                                 directory (e.g. "offline_pose_tracker")
    RECON_FILE_PATTERN   str   — filename pattern within RECON_SUBPATH; {key} is
                                 replaced with each camera key, e.g.
                                 "{key}_object_pose.npz" -> "orbbec_object_pose.npz"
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

    {recording_dir}/{RECON_SUBPATH}/{RECON_FILE_PATTERN.format(key=key)}
        One .npz per camera key from the offline ICP pose tracker. Expected keys:
            T_robot_from_cad  (N,4,4) float — object pose in robot/world frame
                              (preferred; used when present)
            T_camera_from_cad (N,4,4) float — object pose in camera frame
                              (fallback when T_robot_from_cad is absent;
                               treated as world frame — no transformation applied)
            frame_idx         (N,)    int   — original frame indices (may be sparse)
            icp_fitness       (N,)    float — ICP fitness score per frame
        Frames missing from the sparse index get a None pose and are filled with
        a zero-position identity-quaternion dummy; their "success" flag is False.

    NOTE on coordinate frame: when T_robot_from_cad is present in the tracker
    output it is used directly (pose already in robot/world frame).  Otherwise,
    if CAM_TO_ROBOT_PATH is set the script loads the 4×4 camera-to-robot matrix
    and applies it to T_camera_from_cad.  If neither is available,
    T_camera_from_cad is used as-is (camera == world frame fallback).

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
            frame_idx    int32   (N,) — sequential counter of saved rendered depth patches (0..N-1)
            recording_frame_idx  int32   (N,) — recording-frame number used for this depth patch (i.e. traj_idx
                                        mod n_recon_frames).  DIGIT images and raw sensor recordings are
                                        indexed by this number, not by frame_idx.  Use this to align
                                        depth patches with their corresponding DIGIT capture.
            timestamp_s  float64 (N,) — per-frame timestamp in seconds
            pose_source  str     (N,) — which RECON_KEY supplied the chosen pose
            fitness      float32 (N,) — ICP fitness (NaN when unavailable)
            pose_success bool    (N,) — whether the tracker reported success
            rgb_{cam}    object  (N,) — absolute paths to RGB images per camera
            depth_{cam}  object  (N,) — absolute paths to depth images per camera
"""
import contextlib
import glob as glob_module
import os
import shutil
import tempfile
import time
import logging
import numpy as np
from mujoco.viewer import launch_passive
import imageio.v2 as iio
from depth_patch_renderer_session.depth_patch_utils.math_renderer_utils import maybe_deg2rad
from depth_patch_renderer_session.depth_patch_utils.robot_renderer_utils import ensure_Tx7
from depth_patch_renderer_session.depth_patch_utils.gripper_renderer_utils import load_gripper_width_series
from depth_patch_renderer_session.depth_patch_utils.camera_3d_pose_renderer_utils import best_pose_by_rmse, load_offline_tracker_poses
from depth_patch_renderer_session.depth_patch_utils.file_readers_utils import recording_root_from_traj
from depth_patch_renderer_session.depth_patch_utils import DepthPatchRenderer
from omegaconf import OmegaConf

logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')


def _make_scaled_mesh_obj(src_mesh_path: str, pca_scale_matrix: np.ndarray,
                          mesh_scale: float, out_path: str) -> str:
    """Write a pre-scaled, centred OBJ that matches what the ICP tracker used.

    Applies ``mesh_scale`` (uniform) then ``pca_scale_matrix`` (3×3) to the
    source mesh vertices — identical to what offline_icp_pose_tracking does
    on-the-fly — and writes the result to ``out_path``.
    """
    import open3d as o3d
    mesh_o3d = o3d.io.read_triangle_mesh(src_mesh_path)
    mesh_o3d.scale(mesh_scale, center=[0, 0, 0])
    vertices = np.asarray(mesh_o3d.vertices)
    centroid = vertices.mean(axis=0)
    vertices = (vertices - centroid) @ pca_scale_matrix.T
    mesh_o3d.vertices = o3d.utility.Vector3dVector(vertices)
    mesh_o3d.compute_vertex_normals()
    o3d.io.write_triangle_mesh(out_path, mesh_o3d)
    logging.info("Wrote pre-scaled mesh OBJ: %s  (mesh_scale=%.4g)", out_path, mesh_scale)
    return out_path


# ------------------ config ------------------
CFG_PATH = "config/gen_touched_depth_patch_real_to_sim.yaml"
cfg = OmegaConf.load(CFG_PATH)
# ------------------ main ------------------
def _load_cam_to_robot(path):
    """Load a 4×4 camera-to-robot matrix from a .npy or .npz file."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        mat = np.load(path)
    elif ext == ".npz":
        d = np.load(path, allow_pickle=True)
        mat = None
        for key in ("cam_to_robot", "T_cam_to_robot", "T", "matrix", "transform"):
            if key in d:
                mat = d[key]
                break
        if mat is None:
            raise KeyError(f"None of the expected keys found in {path}: {list(d.keys())}")
    else:
        raise ValueError(f"Unsupported cam-to-robot file extension: {ext}")
    mat = np.asarray(mat)
    if mat.shape != (4, 4):
        raise ValueError(f"cam_to_robot must be (4,4), got {mat.shape}")
    return mat


def main():
    # ------------------------------------------------------------------
    # Load camera-to-robot transform once (used for all recordings when
    # the offline tracker did not save T_robot_from_cad).
    # ------------------------------------------------------------------
    cam_to_robot = None
    cam_to_robot_path = cfg.get("CAM_TO_ROBOT_PATH", None)
    if cam_to_robot_path and os.path.isfile(str(cam_to_robot_path)):
        try:
            cam_to_robot = _load_cam_to_robot(cam_to_robot_path)
            logging.info("Loaded cam-to-robot transform from: %s", cam_to_robot_path)
        except Exception as e:
            logging.warning("Could not load cam-to-robot matrix from %s: %s", cam_to_robot_path, e)
    elif cam_to_robot_path:
        logging.warning("CAM_TO_ROBOT_PATH set but file not found: %s", cam_to_robot_path)

    # ------------------------------------------------------------------
    # Walk Objects_parent_path recursively to collect all recording dirs
    # across all object types and object instances.
    # ------------------------------------------------------------------
    # Structure: Objects_parent_path/<obj_type>/<instance>/<extracted_recording>/
    # OBJECTS_TO_PROCESS: {obj_type: [instance_names] or null (= all instances)}
    collection_dir = cfg.Objects_parent_path
    objects_to_process = OmegaConf.to_container(cfg.OBJECTS_TO_PROCESS, resolve=True)
    extracted_dirs = []  # list of (path, obj_type)
    for obj_type, instances_filter in sorted(objects_to_process.items()):
        obj_type_path = os.path.join(collection_dir, obj_type)
        if not os.path.isdir(obj_type_path):
            logging.warning("Object type dir not found: %s; skipping.", obj_type_path)
            continue
        for instance in sorted(os.listdir(obj_type_path)):
            if instances_filter is not None and instance not in instances_filter:
                continue
            instance_path = os.path.join(obj_type_path, instance)
            if not os.path.isdir(instance_path):
                continue
            for recording in sorted(os.listdir(instance_path)):
                if not recording.startswith(cfg.EXTRACTED_DIR_PREFIX):
                    continue
                extracted_folder_path = os.path.join(instance_path, recording)
                if not os.path.isdir(extracted_folder_path):
                    continue
                existing_output_dir = os.path.join(extracted_folder_path, cfg.OUTPUT_DIR_NAME)
                if not cfg.get("OVERWRITE", False) and os.path.isdir(existing_output_dir) and os.listdir(existing_output_dir):
                    continue
                extracted_dirs.append((extracted_folder_path, obj_type))

    extracted_dirs.sort(key=lambda x: x[0])
    for recording_dir, _ in extracted_dirs:
        cfg.TRAJ_PATH = os.path.join(recording_dir, cfg.TRAJ_SUBPATH)

        # ------------------------------------------------------------------
        # Discover per-recording source mesh.
        # Prefer mesh.obj (the vertex-colored mesh matching the ICP PLY),
        # fall back to any .obj that is not a *_old* variant.
        # ------------------------------------------------------------------
        mesh_dir = os.path.join(recording_dir, cfg.MESH_DIR_SUBPATH)
        preferred_obj = os.path.join(mesh_dir, "mesh.obj")
        if os.path.isfile(preferred_obj):
            src_mesh_path = preferred_obj
        else:
            obj_files = [f for f in sorted(glob_module.glob(os.path.join(mesh_dir, "*.obj")))
                         if "_old" not in os.path.basename(f)]
            if not obj_files:
                obj_files = sorted(glob_module.glob(os.path.join(mesh_dir, "*.obj")))
            if not obj_files:
                logging.warning("No .obj mesh found under %s; skipping recording.", mesh_dir)
                continue
            src_mesh_path = obj_files[0]
            if len(obj_files) > 1:
                logging.warning("Multiple .obj files found; using: %s", src_mesh_path)

        # ------------------------------------------------------------------
        # Load pca_scale_matrix and mesh_scale_scalar from the ICP NPZ so the
        # renderer uses the same effective mesh shape as the pose tracker.
        # ------------------------------------------------------------------
        RECON_KEYS = list(getattr(cfg, "RECON_KEYS", ["orbbec"]))
        recon_subdir = os.path.join(recording_dir, cfg.RECON_SUBPATH)
        recon_file_pattern = cfg.get("RECON_FILE_PATTERN", "{key}_object_pose.npz")

        pca_scale_matrix = np.eye(3)
        mesh_scale_scalar = 1.0
        for key in RECON_KEYS:
            npz_candidate = os.path.join(recon_subdir, recon_file_pattern.format(key=key))
            if os.path.isfile(npz_candidate):
                _d = np.load(npz_candidate, allow_pickle=True)
                if "pca_scale_matrix" in _d:
                    pca_scale_matrix = np.asarray(_d["pca_scale_matrix"])
                if "mesh_scale_scalar" in _d:
                    mesh_scale_scalar = float(_d["mesh_scale_scalar"])
                logging.info(
                    "Loaded pca_scale_matrix (det=%.4f) and mesh_scale=%.4g from %s\npca_scale_matrix:\n%s",
                    np.linalg.det(pca_scale_matrix), mesh_scale_scalar, npz_candidate,
                    np.array2string(pca_scale_matrix, precision=4, suppress_small=True),
                )
                break
        else:
            logging.warning("No ICP NPZ found in %s; using identity scale.", recon_subdir)

        # Write a temp OBJ with the combined scale applied (same transform ICP uses).
        tmp_mesh = tempfile.NamedTemporaryFile(
            mode='wb', dir=mesh_dir, suffix='_scaled.obj', delete=False
        )
        tmp_mesh.close()
        scaled_mesh_path = _make_scaled_mesh_obj(
            src_mesh_path, pca_scale_matrix, mesh_scale_scalar, tmp_mesh.name
        )

        # Initialize reusable depth patch renderer (per recording, as mesh differs)
        depth_renderer = DepthPatchRenderer(
            scene_xml_path=cfg.MJ_XML,
            render_width=cfg.RENDER_W,
            render_height=cfg.RENDER_H,
            gripper_min_width_m=cfg.GRIPPER_MIN_WIDTH_M,
            gripper_max_width_m=cfg.GRIPPER_MAX_WIDTH_M,
            gripper_default_cmd=cfg.GRIPPER_DEFAULT_CMD,
            object_mesh_path=scaled_mesh_path,
            object_scale_path=None,
            object_body_name=cfg.OBJECT_BODY_NAME,
        )

        # Load arm trajectory
        logging.info("Loading trajectory: %s", cfg.TRAJ_PATH)
        joint_traj = maybe_deg2rad(ensure_Tx7(np.load(cfg.TRAJ_PATH)))
        n_traj_frames = joint_traj.shape[0]

        # Load gripper widths
        widths = load_gripper_width_series(cfg.TRAJ_PATH)
        n_gripper_frames = len(widths) if widths is not None else 0

        # Load reconstructor poses — one NPZ file per camera key
        recon_paths = {
            key: os.path.join(recon_subdir, recon_file_pattern.format(key=key))
            for key in RECON_KEYS
        }

        rmse_reject_percentile = cfg.get("ICP_RMSE_REJECT_PERCENTILE", None)
        poses_by_key = {}
        n_recon_frames = 0
        for key in RECON_KEYS:
            kpath = recon_paths[key]
            logging.info("Loading reconstructor poses [%s]: %s", key, kpath)
            kposes, kn = load_offline_tracker_poses(
                kpath, [key],
                camera_to_world=cam_to_robot,
                rmse_reject_percentile=rmse_reject_percentile,
            )
            poses_by_key.update(kposes)
            n_recon_frames = max(n_recon_frames, kn)


        # Set up output folder
        out_dir = os.path.join(recording_root_from_traj(cfg.TRAJ_PATH), cfg.OUTPUT_DIR_NAME)
        os.makedirs(out_dir, exist_ok=True)

        # Get camera names from renderer
        cam_names = depth_renderer.get_camera_names()

        # Initialize manifest buffers (for .npz)
        manifest = {
            "frame_idx": [],
            "recording_frame_idx": [],
            "timestamp_s": [],
            "pose_source": [],
            "fitness": [],
            "icp_rmse": [],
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

        if frame_dt is None or cfg.FALLBACK_FPS > -1:
            frame_dt = 1.0 / cfg.FALLBACK_FPS
            logging.info("Frame Δt fallback: %.6f s (%.3f Hz).", frame_dt, cfg.FALLBACK_FPS)


        # ----- frame loop -----
        frame_idx = 0
        save_every = int(cfg.get("SAVE_EVERY", 1))
        show_viewer = bool(cfg.get("SHOW_VIEWER", False))

        ctx = (launch_passive(depth_renderer.model, depth_renderer.data)
               if show_viewer else contextlib.nullcontext())
        last_log = time.time()

        with ctx as viewer:
            for traj_idx in range(n_traj_frames):
                gripper_idx = traj_idx % n_gripper_frames if n_gripper_frames > 0 else -1
                recording_frame_idx = traj_idx % n_recon_frames if n_recon_frames > 0 else -1

                # --- Decide pose for this frame ---
                chosen_key, sel_pos, sel_quat, sel_fitness, sel_meta = (None, None, None, None, {})
                if n_recon_frames > 0:
                    min_fitness = float(cfg.get("MIN_ICP_FITNESS", 0.0))
                    chosen_key, sel_pos, sel_quat, sel_fitness, sel_meta = best_pose_by_rmse(poses_by_key, RECON_KEYS, recording_frame_idx, min_fitness=min_fitness)

                # Skip frames with no valid pose — no rendering needed
                if sel_pos is None or sel_quat is None:
                    continue

                pose_source  = chosen_key or ""
                fitness_val  = float(sel_fitness) if (sel_fitness is not None and np.isfinite(sel_fitness)) else np.nan
                pose_success = bool(sel_meta.get("success", False))

                # Get gripper width for this frame
                gripper_width = float(widths[gripper_idx]) if widths is not None and n_gripper_frames > 0 else None

                # Use the reusable renderer to render the frame
                render_output = depth_renderer.render_frame(
                    object_pose=(sel_pos, sel_quat),
                    robot_qpos=joint_traj[traj_idx],
                    gripper_width=gripper_width,
                    n_sim_steps=int(cfg.N_SIM_STEPS),
                )

                # Save images and append manifest entry
                if frame_idx % save_every == 0:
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
                    if timestamps is not None and n_recon_frames > 0 and 0 <= recording_frame_idx < len(timestamps):
                        timestamp = float(timestamps[recording_frame_idx])
                    else:
                        timestamp = float(traj_idx) * frame_dt

                    manifest["frame_idx"].append(frame_idx)
                    manifest["recording_frame_idx"].append(recording_frame_idx if n_recon_frames > 0 else -1)
                    manifest["timestamp_s"].append(timestamp)
                    manifest["pose_source"].append(pose_source)
                    manifest["fitness"].append(fitness_val)
                    manifest["icp_rmse"].append(float(sel_meta.get("rmse", float("nan"))))
                    manifest["pose_success"].append(pose_success)
                    for cam_name in cam_names:
                        manifest["rgb_paths"][cam_name].append(cam_rgb_paths.get(cam_name, ""))
                        manifest["depth_paths"][cam_name].append(cam_depth_paths.get(cam_name, ""))

                frame_idx += 1

                if show_viewer:
                    viewer.sync()

                now = time.time()
                if now - last_log > 1.0:
                    last_log = now
                    rmse_val = sel_meta.get("rmse", float("nan"))
                    logging.info(
                        "frame %d/%d | q=%+.3f | grip=%.1f | pose_from=%s | fitness=%s | rmse=%s | success=%s",
                        frame_idx, n_traj_frames,
                        float(joint_traj[traj_idx, 0]),
                        float(depth_renderer.data.ctrl[depth_renderer.act_id]) if depth_renderer.act_id is not None else float('nan'),
                        pose_source or "None",
                        None if not np.isfinite(fitness_val) else fitness_val,
                        None if not np.isfinite(rmse_val) else rmse_val,
                        pose_success,
                    )
        logging.info("End of trajectory reached.")

        # ---- Write manifest to NPZ ----
        manifest_path = os.path.join(out_dir, "manifest.npz")

        manifest_arrays = {
            "frame_idx": np.array(manifest["frame_idx"], dtype=np.int32),
            "recording_frame_idx": np.array(manifest["recording_frame_idx"], dtype=np.int32),
            "timestamp_s": np.array(manifest["timestamp_s"], dtype=np.float64),
            "pose_source": np.array(manifest["pose_source"]),
            "fitness": np.array(manifest["fitness"], dtype=np.float32),
            "icp_rmse": np.array(manifest["icp_rmse"], dtype=np.float32),
            "pose_success": np.array(manifest["pose_success"], dtype=bool),
        }
        # Add camera string arrays as object dtype
        for cam_name, paths in manifest["rgb_paths"].items():
            manifest_arrays[f"rgb_{cam_name}"] = np.array(paths, dtype=object)
        for cam_name, paths in manifest["depth_paths"].items():
            manifest_arrays[f"depth_{cam_name}"] = np.array(paths, dtype=object)

        np.savez_compressed(manifest_path, **manifest_arrays)
        logging.info("Saved manifest: %s (frames=%d)", manifest_path, len(manifest["frame_idx"]))

        # Clean up renderer and temp scaled mesh
        depth_renderer.close()
        try:
            os.unlink(tmp_mesh.name)
        except OSError:
            pass

if __name__ == "__main__":
    main()
