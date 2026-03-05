import os
import time
import logging
import numpy as np
import mujoco as mj
from mujoco.viewer import launch_passive
import imageio.v2 as iio
from depth_patch_renderer_session.visual_patch_utils.math_renderer_utils import maybe_deg2rad
from depth_patch_renderer_session.visual_patch_utils.robot_renderer_utils import ensure_Tx7, choose_arm_mapping
from depth_patch_renderer_session.visual_patch_utils.gripper_renderer_utils import (
                                   load_gripper_width_series,
                                   find_gripper_actuator,
                                   detect_ctrl_range,
                                   width_to_ctrl)
from depth_patch_renderer_session.visual_patch_utils.camera_3d_pose_renderer_utils import best_pose_by_fitness, load_recon_poses, parse_orbbec_pose, series_is_fully_valid
from depth_patch_renderer_session.visual_patch_utils.object_renderer_utils import find_strawberry_body
from depth_patch_renderer_session.visual_patch_utils.file_readers_utils import recording_root_from_traj
from omegaconf import OmegaConf

logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')
# ------------------ config ------------------
CFG_PATH = "config/visual_patch_renderer.yaml"
cfg = OmegaConf.load(CFG_PATH)

def materialize_xml_template(
    template_xml_path,
    output_xml_path,
    strawberry_mesh_path,
):
    with open(template_xml_path, "r") as f:
        xml_text = f.read()

    xml_text = xml_text.replace(
        "{{STRAWBERRY_MESH_PATH}}",
        strawberry_mesh_path
    )

    # xml_text = xml_text.replace(
    #     "{{STRAWBERRY_SCALE}}",
    #     strawberry_scale_str
    # )

    with open(output_xml_path, "w") as f:
        f.write(xml_text)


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
                # if os.path.isdir(f"{extracted_folder_path}/cam_renders"):
                #     if len(os.listdir(f"{extracted_folder_path}/cam_renders")) > 0: #don't overwrite if cam_renders already has content
                #         continue
                os.makedirs(os.path.join(extracted_folder_path, "cam_renders"), exist_ok=True)
                if os.path.isdir(extracted_folder_path):
                    file_names.append(extracted_folder_path)

    # sort file names
    file_names.sort()
    for recording_idx, file_name in enumerate(file_names):
        cfg.TRAJ_PATH = os.path.join(file_name, "robot_joint_states/robot_joint_states.npy")
        cfg.RECON_PATH = os.path.join(file_name, "reconstructor_output/reconstructor_output.npy")

        strawberry_mesh_path = os.path.join(file_name, "sam3d_mesh/mesh.obj")
        # scale_path = os.path.join(strawberry_base_dir, "pose.npz")

        if not os.path.isfile(strawberry_mesh_path):
            raise FileNotFoundError(f"Strawberry mesh not found: {strawberry_mesh_path}")

        generated_xml = cfg.MJ_XML.replace(".xml", "_generated.xml")

        materialize_xml_template(
            cfg.MJ_XML,
            generated_xml,
            strawberry_mesh_path

        )

        logging.info("Loading model: %s", generated_xml)
        model = mj.MjModel.from_xml_path(generated_xml)
        data  = mj.MjData(model)

        # Load arm trajectory
        logging.info("Loading trajectory: %s", cfg.TRAJ_PATH)
        qrec = maybe_deg2rad(ensure_Tx7(np.load(cfg.TRAJ_PATH)))
        Tq = qrec.shape[0]
        arm_idx, arm_names = choose_arm_mapping(model)
        logging.info("Arm mapping: %s", list(zip(range(7), arm_names, arm_idx)))
        data.qpos[arm_idx] = qrec[0]
        data.qvel[:] = 0.0
        mj.mj_forward(model, data)

        # Load gripper widths -> command
        widths = load_gripper_width_series(cfg.TRAJ_PATH)
        act_id = find_gripper_actuator(model)
        if widths is not None and act_id is not None:
            lo, hi = detect_ctrl_range(model, act_id)
            grip_cmd = width_to_ctrl(widths, lo, hi)
            Tg = grip_cmd.shape[0]
            logging.info("Gripper command series length: %d (ctrl range [%.1f, %.1f]).", Tg, lo, hi)
        else:
            grip_cmd = None
            Tg = 0

        # Load reconstructor poses (optional strawberry)
        logging.info("Loading reconstructor poses: %s", cfg.RECON_PATH)
        strawberry = find_strawberry_body(model)

        RECON_KEYS = list(getattr(cfg, "RECON_KEY", ["orbbec"]))
        ROLLOUT_POLICY = str(getattr(cfg, "ROLLOUT_POLICY", "ALL_FULL")).upper()

        logging.info("Loading reconstructor poses: %s", cfg.RECON_PATH)

        # camera-wise calibration matrices
        CAMERA_CALIB_PATHS = {
            "orbbec": "/home/opid30up/ontouch/calibration/data/orbbec_12_02_1/robotbase_camera_transform_orbbec_12_02_1_fr4.npy",
            "rs_D435": "/home/opid30up/ontouch/calibration/data/rs_D435_12_02/robotbase_camera_transform_rs_D435_12_02_fr4.npy",
            "rs_D405": "/home/opid30up/ontouch/calibration/data/rs_D405_12_02/robotbase_camera_transform_rs_D405_12_02_fr4.npy",
        }

        CAMERA_TO_WORLD = {}

        for cam, path in CAMERA_CALIB_PATHS.items():
            if not os.path.isfile(path):
                raise FileNotFoundError(f"Calibration file missing for {cam}: {path}")
            CAMERA_TO_WORLD[cam] = np.load(path, allow_pickle=True)

        logging.info(
            "Loaded calibration matrices for cameras: %s",
            list(CAMERA_TO_WORLD.keys())
        )

        # ---- load reconstructor poses (camera-FRAME BASED STILL) ----
        poses_by_key, Tr = load_recon_poses(
            cfg.RECON_PATH,
            RECON_KEYS,
            CAMERA_TO_WORLD
        )

        RMSE_PERCENTILE = 70  # adjust as needed (70–90 common)

        rmse_thresholds = {}

        for key in RECON_KEYS:
            rmses = []

            for (_, _, _, meta) in poses_by_key[key]:
                rmse = meta.get("rmse", np.nan)
                if np.isfinite(rmse):
                    rmses.append(rmse)

            if len(rmses) > 0:
                threshold = np.percentile(rmses, RMSE_PERCENTILE)
                rmse_thresholds[key] = threshold
                logging.info(
                    "RMSE threshold for %s = %.6f (p%d over %d samples)",
                    key, threshold, RMSE_PERCENTILE, len(rmses)
                )
            else:
                rmse_thresholds[key] = np.inf
                logging.warning(
                    "No valid RMSE values for %s; threshold set to inf",
                    key
                )

        # A_inverse = np.load("/home/opid30up/ontouch/calibration/data/orbbec_06_11/robotbase_camera_transform_orbbec_06_11_fr4.npy",allow_pickle=True)
        # A_inverse = np.linalg.inv(A_inverse)
        # B = np.load("/home/opid30up/ontouch/calibration/data/orbbec_08_02_1/robotbase_camera_transform_orbbec_08_02_1_fr4.npy",allow_pickle=True)
        # poses_by_key, Tr = load_recon_poses(cfg.RECON_PATH, RECON_KEYS, np.dot(B, A_inverse))
        # poses_by_key, Tr = load_recon_poses(cfg.RECON_PATH, RECON_KEYS, B)

        # Set up renderer & output folder
        out_dir = os.path.join(recording_root_from_traj(cfg.TRAJ_PATH), "cam_renders")
        os.makedirs(out_dir, exist_ok=True)
        render_w, render_h = cfg.RENDER_W, cfg.RENDER_H
        renderer = mj.Renderer(model, width=render_w, height=render_h)
        cameras = ["cam_left_digit", "cam_right_digit"]
        cam_info = []
        for name in cameras:
            cid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_CAMERA, name)
            if cid >= 0:
                cam_info.append((cid, name))
        if not cam_info:
            logging.warning("No named digit cameras found, will not render digit views.")
        else:
            logging.info("Using cameras: %s", [n for _, n in cam_info])
        cam_names = [n for _, n in cam_info]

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

        # rest of your code continues unchanged …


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
            frame_dt = 1.0 / .0
            logging.info("Frame Δt fallback: %.6f s (30.000 Hz).", frame_dt)
        frame_dt = 1.0/100.0 # TODO: hardcoded maximum frequency with dt almost equals to zero
        print("Overriding frame_dt to %.6f s (%.3f Hz) for testing.", frame_dt, 1.0/frame_dt)

        # ---- rollout -> saving toggle ----
        if ROLLOUT_POLICY == "ALL_FULL":
            rollout_ready = all(series_is_fully_valid(poses_by_key[k]) for k in RECON_KEYS)
        elif ROLLOUT_POLICY == "ANY_FULL":
            rollout_ready = any(series_is_fully_valid(poses_by_key[k]) for k in RECON_KEYS)
        else:
            rollout_ready = all(series_is_fully_valid(poses_by_key[k]) for k in RECON_KEYS)  # default

        saving_enabled = bool(rollout_ready)
        saving_enabled = True # FORCE saving for all sessions/
        logging.info("Rollout policy=%s | saving_enabled=%s", ROLLOUT_POLICY, saving_enabled)

        # ----- frame loop -----
        frame_idx = 0
        save_every = 1   # save every Nth frame

        with launch_passive(model, data) as viewer:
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

                    # arm joints
                    data.qpos[arm_idx] = qrec[iq]
                    data.qvel[:] = 0.0

                    # gripper command
                    if act_id is not None and grip_cmd is not None:
                        data.ctrl[act_id] = float(grip_cmd[ig])
                    elif act_id is not None:
                        data.ctrl[act_id] = cfg.GRIPPER_DEFAULT_CMD

                    # --- Decide pose for this frame (always compute for manifest/logging) ---
                    chosen_key, p_sel, q_sel, f_sel, meta_sel = (None, None, None, None, {})
                    if Tr > 0:
                        chosen_key, p_sel, q_sel, f_sel, meta_sel = best_pose_by_fitness(poses_by_key, RECON_KEYS, it)

                        # # ---- Per-camera RMSE filtering AFTER best pose selection ----
                        # rmse_val = float(meta_sel.get("rmse", np.nan)) if meta_sel else np.nan
                        # rmse_valid = True

                        # if chosen_key is not None:
                        #     threshold = rmse_thresholds.get(chosen_key, np.inf)

                        #     if not np.isfinite(rmse_val) or rmse_val > threshold:
                        #         rmse_valid = False
                        #         p_sel = None
                        #         q_sel = None
                        #         logging.debug(
                        #             "Frame %d rejected | cam=%s | rmse=%.6f > %.6f",
                        #             frame_idx,
                        #             chosen_key,
                        #             rmse_val,
                        #             threshold
                        #         )


                    # Apply pose to sim only if we have a strawberry and plan to save
                    if strawberry and Tr > 0 and saving_enabled and (p_sel is not None and q_sel is not None):
                        mode, body_id, handle, name = strawberry
                        if mode == "mocap":
                            data.mocap_pos[handle]  = p_sel
                            data.mocap_quat[handle] = q_sel
                        elif mode == "free":
                            qadr = handle
                            data.qpos[qadr:qadr+7] = np.array([p_sel[0], p_sel[1], p_sel[2], q_sel[0], q_sel[1], q_sel[2], q_sel[3]])

                    # Normalize fields for manifest/logging
                    pose_source  = chosen_key or ""
                    fitness_val  = float(f_sel) if (f_sel is not None and np.isfinite(f_sel)) else np.nan
                    # pose_success = bool(meta_sel.get("success", False) and rmse_valid)
                    pose_success = bool(meta_sel.get("success", False))
                    last_pose_source = pose_source
                    last_fitness_val = fitness_val
                    last_pose_success = pose_success

                    mj.mj_forward(model, data)

                    # after setting arm qpos and strawberry pose each frame:
                    data.qvel[:] = 0.0
                    mj.mj_forward(model, data)

                    for _ in range(10):
                        mj.mj_step(model, data)

                    # render & (optionally) save from each camera
                    cam_rgb_paths = {}
                    cam_depth_paths = {}

                    for _, cam_name in cam_info:
                        # ---- RGB ----
                        renderer.update_scene(data, camera=cam_name)
                        rgb = renderer.render()  # HxWx3 uint8

                        # ---- Depth (meters) ----
                        renderer.enable_depth_rendering()
                        renderer.update_scene(data, camera=cam_name)
                        depth_m = renderer.render()   # HxW float32, depth in meters
                        renderer.disable_depth_rendering()

                        if saving_enabled and (frame_idx % save_every == 0):
                            rgb_path   = os.path.join(out_dir, f"{cam_name}_{frame_idx:06d}.png")
                            depth_path = os.path.join(out_dir, f"{cam_name}_{frame_idx:06d}_depth.png")

                            # Save RGB
                            iio.imwrite(rgb_path, rgb)

                            # Save depth (uint16 mm)
                            # Replace invalid depth values
                            depth_m_clean = np.nan_to_num(
                                depth_m,
                                nan=0.0,
                                posinf=0.0,
                                neginf=0.0
                            )

                            # Convert meters → millimeters → uint16
                            depth_mm = np.clip(depth_m_clean * 1000.0, 0, 65535).astype(np.uint16)

                            iio.imwrite(depth_path, depth_mm)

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

                if now - last_log > frame_dt:
                    last_log = now
                    logging.info(
                        "q=%+.3f | grip=%.1f | pose_from=%s | fitness=%s | success=%s | saving=%s",
                        float(qrec[iq, 0]),
                        float(data.ctrl[act_id]) if act_id is not None else float('nan'),
                        (last_pose_source if last_pose_source else "None"),
                        (None if not np.isfinite(last_fitness_val) else last_fitness_val),
                        last_pose_success,
                        saving_enabled
                    )
                # TODO:: break when the trajectory is done, don't loop forever
                if iq == Tq - 1:
                    logging.info("End of trajectory reached.")
                    viewer.close()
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

if __name__ == "__main__":
    main()