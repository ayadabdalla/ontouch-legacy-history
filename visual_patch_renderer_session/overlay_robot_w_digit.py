import os
import time
import logging
import numpy as np
import mujoco as mj
from mujoco.viewer import launch_passive
import imageio.v2 as iio
from math_renderer_utils import maybe_deg2rad
from robot_renderer_utils import ensure_Tx7, choose_arm_mapping
from gripper_renderer_utils import (
                                   load_gripper_width_series,
                                   find_gripper_actuator,
                                   detect_ctrl_range,
                                   width_to_ctrl)
from camera_renderer_utils import parse_orbbec_pose
from object_renderer_utils import find_strawberry_body
from file_readers_utils import recording_root_from_traj
from omegaconf import OmegaConf

logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')
# ------------------ config ------------------
CFG_PATH = "config/visual_patch_renderer.yaml"
cfg = OmegaConf.load(CFG_PATH)
# ------------------ main ------------------
def main():
    # Load model from file path (no inline XML)
    logging.info("Loading model: %s", cfg.MJ_XML)
    model = mj.MjModel.from_xml_path(cfg.MJ_XML)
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
    try:
        recon = np.load(cfg.RECON_PATH, allow_pickle=True)
        poses = []
        for i in range(len(recon)):
            entry = recon[i]
            payload = entry.get(cfg.RECON_KEY, None) if isinstance(entry, dict) else None
            if payload is None:
                poses.append((None, None)); continue
            p, q = parse_orbbec_pose(payload, cfg.CAMERA_TO_WORLD)
            poses.append((p, q))
        Tr = len(poses)
        logging.info("Loaded %d strawberry poses (key='%s').", Tr, cfg.RECON_KEY)
        if Tr > 1:
            valid = np.array([p is not None for p, q in poses], dtype=bool)
            samps = [poses[i][0] for i in range(min(Tr, len(poses))) if valid[i]]
            if len(samps) >= 2:
                diffs = [np.linalg.norm(samps[i] - samps[i-1]) for i in range(1, len(samps))]
                if np.max(diffs) < 1e-6:
                    logging.warning("Strawberry poses appear constant across frames (max Δpos < 1e-6).")
    except Exception as e:
        logging.warning("Failed to load reconstructor poses: %s", e)
        poses, Tr = [], 0

    strawberry = find_strawberry_body(model)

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

    # load timestamps if available
    TIMESTAMPS_PATH = os.path.join(recording_root_from_traj(cfg.TRAJ_PATH),"timestamps/timestamps.npy")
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
                logging.ERROR("Timestamps appear constant")
        else:
            logging.ERROR("Not enough timestamps, size=%d", len(ts))
    else:
        logging.ERROR("No timestamps found, file: %s", TIMESTAMPS_PATH)
        
    # ----- frame loop -----
    frame_idx = 0
    save_every = 1   # save every Nth frame

    with launch_passive(model, data) as viewer:
        start = time.time()
        next_tick = start + frame_dt
        iq = 0
        ir = 0
        ig = 0
        last_log = start

        while viewer.is_running():
            now = time.time()
            if now >= next_tick:
                iq = (iq + 1) % Tq
                if Tr > 0: ir = (ir + 1) % Tr
                if Tg > 0: ig = (ig + 1) % Tg

                # arm joints
                data.qpos[arm_idx] = qrec[iq]
                data.qvel[:] = 0.0

                # gripper command
                if act_id is not None and grip_cmd is not None:
                    data.ctrl[act_id] = float(grip_cmd[ig])
                elif act_id is not None:
                    data.ctrl[act_id] = cfg.GRIPPER_DEFAULT_CMD

                # strawberry pose
                if strawberry and Tr > 0:
                    mode, body_id, handle, name = strawberry
                    pos, quat = poses[ir]
                    if pos is not None and quat is not None:
                        if mode == "mocap":
                            data.mocap_pos[handle]  = pos
                            data.mocap_quat[handle] = quat
                        elif mode == "free":
                            qadr = handle
                            data.qpos[qadr:qadr+7] = np.array([pos[0],pos[1],pos[2],
                                                               quat[0],quat[1],quat[2],quat[3]])

                mj.mj_forward(model, data)

                # after setting arm qpos and strawberry pose each frame:
                data.qvel[:] = 0.0
                mj.mj_forward(model, data)

                for _ in range(10):
                    mj.mj_step(model, data)

                # render & save from each camera
                for cam_id, cam_name in cam_info:
                    # ---- RGB ----
                    renderer.update_scene(data, camera=cam_name)
                    rgb = renderer.render()  # HxWx3 uint8
                    if frame_idx % save_every == 0:
                        iio.imwrite(os.path.join(out_dir, f"{cam_name}_{frame_idx:06d}.png"), rgb)

                    # ---- Depth (meters) ----
                    renderer.enable_depth_rendering()
                    renderer.update_scene(data, camera=cam_name)
                    depth_m = renderer.render()   # HxW float32, depth in meters
                    renderer.disable_depth_rendering()

                    if frame_idx % save_every == 0:
                        # Option A: Save lossless float (EXR) to preserve meters exactly
                        iio.imwrite(os.path.join(out_dir, f"{cam_name}_{frame_idx:06d}_depth.exr"), depth_m)

                        # Option B: Save 16-bit PNG in millimeters (good for many toolchains)
                        depth_mm = np.clip(depth_m * 1000.0, 0, 65535).astype(np.uint16)
                        iio.imwrite(os.path.join(out_dir, f"{cam_name}_{frame_idx:06d}_depth.png"), depth_mm)

                frame_idx += 1

                next_tick += frame_dt

            viewer.sync()

            if now - last_log > 1.0:
                last_log = now
                jval = float(qrec[iq,0])
                gval = float(data.ctrl[act_id]) if act_id is not None else float('nan')
                if strawberry and Tr > 0:
                    pos, quat = poses[ir]
                    if pos is not None:
                        logging.info("Frame q=%+.3f | grip=%.1f | strawberry pos=(%.3f, %.3f, %.3f)",
                                     jval, gval, pos[0], pos[1], pos[2])
                    else:
                        logging.info("Frame q=%+.3f | grip=%.1f | strawberry: missing pose", jval, gval)
                else:
                    logging.info("Frame q=%+.3f | grip=%.1f | strawberry: not controlled", jval, gval)

if __name__ == "__main__":
    main()
