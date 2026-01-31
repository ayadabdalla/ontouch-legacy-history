import os
import time
import logging
import numpy as np
import mujoco as mj
from mujoco.viewer import launch_passive
import imageio.v2 as iio
from depth_patch_renderer_session.visual_patch_utils.math_renderer_utils import maybe_deg2rad
from depth_patch_renderer_session.visual_patch_utils.robot_renderer_utils import ensure_Tx7
from depth_patch_renderer_session.visual_patch_utils.gripper_renderer_utils import load_gripper_width_series
from depth_patch_renderer_session.visual_patch_utils.camera_3d_pose_renderer_utils import best_pose_by_fitness, load_recon_poses, series_is_fully_valid
from depth_patch_renderer_session.visual_patch_utils.file_readers_utils import recording_root_from_traj
from depth_patch_renderer_session.visual_patch_utils import DepthPatchRenderer
from omegaconf import OmegaConf

logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')
# ------------------ config ------------------
CFG_PATH = "config/visual_patch_renderer.yaml"
cfg = OmegaConf.load(CFG_PATH)
# ------------------ main ------------------
def main():
    # Load model from file path (no inline XML)
    collection_dir = cfg.Parent_path
    file_names = []
    for root, dirs, files in os.walk(collection_dir):
        for dir in dirs:
            if dir.startswith("extracted_"):
                extracted_folder_path = os.path.join(root, dir)
                # Check if there's a corresponding extracted_ folder
                if os.path.isdir(f"{extracted_folder_path}/cam_renders"):
                    # if the directory is not empty,
                    if os.listdir(f"{extracted_folder_path}/cam_renders"):
                        continue
                if os.path.isdir(extracted_folder_path):
                    file_names.append(extracted_folder_path)

    # sort file names
    file_names.sort()
    for file_name in file_names:
        cfg.TRAJ_PATH = os.path.join(file_name, "robot_joint_states/robot_joint_states.npy")
        cfg.RECON_PATH = os.path.join(file_name, "sam3D_output_orbbec/sam3D_all_frames.npy")

        # Initialize reusable depth patch renderer
        depth_renderer = DepthPatchRenderer(
            scene_xml_path=cfg.MJ_XML,
            render_width=cfg.RENDER_W,
            render_height=cfg.RENDER_H,
            gripper_min_width_m=cfg.GRIPPER_MIN_WIDTH_M,
            gripper_max_width_m=cfg.GRIPPER_MAX_WIDTH_M,
            gripper_default_cmd=cfg.GRIPPER_DEFAULT_CMD,
        )

        # Load arm trajectory
        logging.info("Loading trajectory: %s", cfg.TRAJ_PATH)
        qrec = maybe_deg2rad(ensure_Tx7(np.load(cfg.TRAJ_PATH)))
        Tq = qrec.shape[0]

        # Load gripper widths
        widths = load_gripper_width_series(cfg.TRAJ_PATH)
        Tg = len(widths) if widths is not None else 0

        # Load reconstructor poses (optional strawberry)
        RECON_KEYS = list(getattr(cfg, "RECON_KEY", ["orbbec"]))
        ROLLOUT_POLICY = str(getattr(cfg, "ROLLOUT_POLICY", "ALL_FULL")).upper()

        logging.info("Loading reconstructor poses: %s", cfg.RECON_PATH)
        poses_by_key, Tr = load_recon_poses(cfg.RECON_PATH, RECON_KEYS, cfg.CAMERA_TO_WORLD)

        # Set up output folder
        out_dir = os.path.join(recording_root_from_traj(cfg.TRAJ_PATH), "cam_renders")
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
        TIMESTAMPS_PATH = os.path.join(recording_root_from_traj(cfg.TRAJ_PATH), "timestamps/timestamps.npy")
        frame_dt = None
        ts = None  # ensure defined even if timestamps not found
        if TIMESTAMPS_PATH and os.path.isfile(TIMESTAMPS_PATH):
            logging.info("Loading timestamps: %s", TIMESTAMPS_PATH)
            ts = np.load(TIMESTAMPS_PATH)
            if len(ts) >= 2:
                diffs = np.diff(ts)
                median_dt = np.median(diffs)
                if median_dt > 1e-6:
                    frame_dt = float(median_dt)
                    logging.info("Using timestamps with median Δt = %.6f s (%.3f Hz).", frame_dt, 1.0/frame_dt)
                else:
                    logging.error("Timestamps appear constant; falling back to 30 Hz.")
            else:
                logging.error("Not enough timestamps, size=%d; falling back to 30 Hz.", len(ts))
        else:
            logging.error("No timestamps found, file: %s; falling back to 30 Hz.", TIMESTAMPS_PATH)

        if frame_dt is None:
            frame_dt = 1.0 / 30.0
            logging.info("Frame Δt fallback: %.6f s (30.000 Hz).", frame_dt)

        # ---- rollout -> saving toggle ----
        if ROLLOUT_POLICY == "ALL_FULL":
            rollout_ready = all(series_is_fully_valid(poses_by_key[k]) for k in RECON_KEYS)
        elif ROLLOUT_POLICY == "ANY_FULL":
            rollout_ready = any(series_is_fully_valid(poses_by_key[k]) for k in RECON_KEYS)
        else:
            rollout_ready = all(series_is_fully_valid(poses_by_key[k]) for k in RECON_KEYS)  # default

        saving_enabled = bool(rollout_ready)
        logging.info("Rollout policy=%s | saving_enabled=%s", ROLLOUT_POLICY, saving_enabled)

        # ----- frame loop -----
        frame_idx = 0
        save_every = 1   # save every Nth frame

        with launch_passive(depth_renderer.model, depth_renderer.data) as viewer:
            start = time.time()
            next_tick = start + frame_dt
            iq = -1
            ig = -1
            it = -1  # reconstructor index
            last_log = start

            # keep last pose info for occasional logs
            last_pose_source = ""
            last_fitness_val = np.nan
            last_pose_success = False

            while viewer.is_running():
                now = time.time()
                if now >= next_tick:
                    iq = (iq + 1) % Tq
                    if Tg > 0: ig = (ig + 1) % Tg
                    if Tr > 0:
                        it = (it + 1) % Tr

                    # --- Decide pose for this frame (always compute for manifest/logging) ---
                    chosen_key, p_sel, q_sel, f_sel, meta_sel = (None, None, None, None, {})
                    if Tr > 0:
                        chosen_key, p_sel, q_sel, f_sel, meta_sel = best_pose_by_fitness(poses_by_key, RECON_KEYS, it)

                    # Prepare object pose tuple
                    object_pose = None
                    if saving_enabled and p_sel is not None and q_sel is not None:
                        object_pose = (p_sel, q_sel)

                    # Get gripper width for this frame
                    gripper_width = float(widths[ig]) if widths is not None and Tg > 0 else None

                    # Use the reusable renderer to render the frame
                    render_output = depth_renderer.render_frame(
                        object_pose=object_pose,
                        robot_qpos=qrec[iq],
                        gripper_width=gripper_width,
                        n_sim_steps=10
                    )

                    # Normalize fields for manifest/logging
                    pose_source  = chosen_key or ""
                    fitness_val  = float(f_sel) if (f_sel is not None and np.isfinite(f_sel)) else np.nan
                    pose_success = bool(meta_sel.get("success", False))
                    last_pose_source = pose_source
                    last_fitness_val = fitness_val
                    last_pose_success = pose_success

                    # Save rendered images
                    cam_rgb_paths = {}
                    cam_depth_paths = {}

                    if saving_enabled and (frame_idx % save_every == 0):
                        for cam_name in cam_names:
                            rgb_path   = os.path.join(out_dir, f"{cam_name}_{frame_idx:06d}.png")
                            depth_path = os.path.join(out_dir, f"{cam_name}_{frame_idx:06d}_depth.png")

                            # Save RGB
                            iio.imwrite(rgb_path, render_output.rgb[cam_name])

                            # Save depth (uint16 mm)
                            iio.imwrite(depth_path, render_output.depth_mm[cam_name])

                            cam_rgb_paths[cam_name] = rgb_path
                            cam_depth_paths[cam_name] = depth_path

                    # Append manifest entry once per saved frame
                    if saving_enabled and (frame_idx % save_every == 0):
                        # Timestamp: prefer sensor ts if available, else wall-clock since start
                        timestamp = None
                        if ts is not None and Tr > 0 and 0 <= it < len(ts):
                            timestamp = float(ts[it])
                        if timestamp is None:
                            timestamp = float(now - start)

                        manifest["frame_idx"].append(frame_idx)
                        manifest["recon_index"].append(it if Tr > 0 else -1)
                        manifest["timestamp_s"].append(timestamp)
                        manifest["pose_source"].append(pose_source)
                        manifest["fitness"].append(fitness_val)
                        manifest["pose_success"].append(pose_success)

                        # Ensure each camera gets an entry (empty string if that camera wasn't saved)
                        for cam_name in cam_names:
                            manifest["rgb_paths"][cam_name].append(cam_rgb_paths.get(cam_name, ""))
                            manifest["depth_paths"][cam_name].append(cam_depth_paths.get(cam_name, ""))

                        frame_idx += 1

                    next_tick += frame_dt

                viewer.sync()

                if now - last_log > 1.0:
                    last_log = now
                    logging.info(
                        "q=%+.3f | grip=%.1f | pose_from=%s | fitness=%s | success=%s | saving=%s",
                        float(qrec[iq, 0]),
                        float(depth_renderer.data.ctrl[depth_renderer.act_id]) if depth_renderer.act_id is not None else float('nan'),
                        (last_pose_source if last_pose_source else "None"),
                        (None if not np.isfinite(last_fitness_val) else last_fitness_val),
                        last_pose_success,
                        saving_enabled
                    )
                # TODO:: break when the trajectory is done, don't loop forever
                if iq == Tq - 1:
                    logging.info("End of trajectory reached.")
                    break  # end of while viewer.is_running()

        # ---- Write manifest to NPZ ----
        manifest_path = os.path.join(out_dir, "manifest.npz")

        np_manifest = {
            "frame_idx": np.array(manifest["frame_idx"], dtype=np.int32),
            "recon_index": np.array(manifest["recon_index"], dtype=np.int32),
            "timestamp_s": np.array(manifest["timestamp_s"], dtype=np.float64),
            "pose_source": np.array(manifest["pose_source"]),
            "fitness": np.array(manifest["fitness"], dtype=np.float32),
            "pose_success": np.array(manifest["pose_success"], dtype=bool),
        }
        # Add camera string arrays as object dtype
        for cam_name, paths in manifest["rgb_paths"].items():
            np_manifest[f"rgb_{cam_name}"] = np.array(paths, dtype=object)
        for cam_name, paths in manifest["depth_paths"].items():
            np_manifest[f"depth_{cam_name}"] = np.array(paths, dtype=object)

        np.savez_compressed(manifest_path, **np_manifest)
        logging.info("Saved manifest: %s (frames=%d)", manifest_path, len(manifest["frame_idx"]))

        # Clean up renderer
        depth_renderer.close()

if __name__ == "__main__":
    main()
