import os
import glob
import time
import logging
import numpy as np
import mujoco as mj
from mujoco.viewer import launch_passive
import imageio.v2 as iio


logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')

# ------------------ paths & constants ------------------
RECORDING_PATH = "/home/epon04yc/ontouch/data/recordings/pick_and_place/extracted_recording_1757419218/robot_joint_states/robot_joint_states.npy"
TRAJ_PATH = "/home/epon04yc/ontouch/data/recordings/pick_and_place/extracted_recording_1757419218/robot_joint_states/robot_joint_states.npy"
MJ_XML    = "/home/epon04yc/ontouch/visual_patch_renderer_session/data/fr3_simple_pick_up_digit_hand_wsensor/model.xml"

RECON_PATH = "/home/epon04yc/ontouch/data/recordings/pick_and_place/extracted_recording_1757419218/reconstructor_output/reconstructor_output.npy"
RECON_KEY  = "orbbec"

TRAJ_RATE_HZ = 10.0
MANUAL_NAMES = [f"fr3_joint{i}_0" for i in range(1,8)]

# If your orbbec poses are in camera frame, set this to your calibrated camera->world (4x4)
ORBBEC_TO_WORLD = np.eye(4)

# Gripper mapping assumptions (tune if you have calibration)
GRIPPER_MIN_WIDTH_M = 0.0       # fully closed (meters between pads)
GRIPPER_MAX_WIDTH_M = 0.13      # fully open  (meters)
GRIPPER_DEFAULT_CMD = 0.0       # fallback command if no data

# ------------------ utils ------------------
def ensure_Tx7(a):
    a = np.asarray(a)
    if a.ndim == 1:
        assert a.size % 7 == 0, "Flat joint array size not divisible by 7."
        a = a.reshape(-1,7)
    if a.shape[1] > 7:
        a = a[:, :7]
    if a.shape[1] < 7:
        raise ValueError(f"Need 7 joints, got {a.shape}.")
    return a

def maybe_deg2rad(q):
    if float(np.max(np.abs(q))) > (2*np.pi + 0.2):
        logging.info("Detected degrees in joint file; converting to radians.")
        q = np.deg2rad(q)
    return q

def get_joint_addr_by_names(model, names):
    idx = []
    for n in names:
        jid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, n)
        if jid < 0: raise KeyError(f"Joint '{n}' not found.")
        if model.jnt_type[jid] != mj.mjtJoint.mjJNT_HINGE:
            raise ValueError(f"Joint '{n}' is not hinge.")
        idx.append(model.jnt_qposadr[jid])
    return idx

def choose_arm_mapping(model):
    for names in ([MANUAL_NAMES] if MANUAL_NAMES else []) + [
        [f"fr3_joint{i}"   for i in range(1,8)],
        [f"fr3_joint{i}_0" for i in range(1,8)],
        [f"panda_joint{i}" for i in range(1,8)],
        [f"franka_joint{i}" for i in range(1,8)],
    ]:
        try:
            idx = get_joint_addr_by_names(model, names)
            logging.info("Using joint order: %s", names)
            return idx, names
        except Exception:
            pass
    # fallback: first 7 hinge joints by qpos address, skip fingers
    names, idx = [], []
    for j in range(model.njnt):
        nm = mj.mj_id2name(model, mj.mjtObj.mjOBJ_JOINT, j) or ""
        if model.jnt_type[j] == mj.mjtJoint.mjJNT_HINGE and not any(s in nm.lower() for s in ("finger","hand","gripper")):
            names.append(nm); idx.append(model.jnt_qposadr[j])
    order = np.argsort(idx)[:7]
    names = [names[i] for i in order]; idx = [idx[i] for i in order]
    logging.warning("Fallback mapping: %s", names)
    return idx, names

def rmat_to_quat_wxyz(R):
    m00,m01,m02 = R[0]; m10,m11,m12 = R[1]; m20,m21,m22 = R[2]
    trace = m00+m11+m22
    if trace > 0:
        s = np.sqrt(trace+1.0)*2.0
        w = 0.25*s
        x = (m21 - m12)/s
        y = (m02 - m20)/s
        z = (m10 - m01)/s
    else:
        if (m00 > m11) and (m00 > m22):
            s = np.sqrt(1.0 + m00 - m11 - m22)*2.0
            w = (m21 - m12)/s
            x = 0.25*s
            y = (m01 + m10)/s
            z = (m02 + m20)/s
        elif m11 > m22:
            s = np.sqrt(1.0 + m11 - m00 - m22)*2.0
            w = (m02 - m20)/s
            x = (m01 + m10)/s
            y = 0.25*s
            z = (m12 + m21)/s
        else:
            s = np.sqrt(1.0 + m22 - m00 - m11)*2.0
            w = (m10 - m01)/s
            x = (m02 + m20)/s
            y = (m12 + m21)/s
            z = 0.25*s
    q = np.array([w,x,y,z], dtype=float)
    q /= np.linalg.norm(q) + 1e-12
    return q

def parse_orbbec_pose(payload):
    val = payload
    if isinstance(val, (list, tuple)) or (isinstance(val, np.ndarray) and val.dtype == object):
        if len(val) == 2:
            T = np.asarray(val[0])
            if T.shape == (4, 4):
                Tw = ORBBEC_TO_WORLD @ T
                R, t = Tw[:3, :3], Tw[:3, 3]
                return t, rmat_to_quat_wxyz(R)
            else:
                logging.warning("orbbec[0] not 4x4 (shape %s); skipping", getattr(T, "shape", None))
                return None, None
        try:
            T = np.asarray(val)
            if T.shape == (4, 4):
                Tw = ORBBEC_TO_WORLD @ T
                R, t = Tw[:3, :3], Tw[:3, 3]
                return t, rmat_to_quat_wxyz(R)
        except Exception:
            pass

    if isinstance(val, dict):
        if "T" in val:
            T = np.asarray(val["T"])
        elif "pose" in val:
            T = np.asarray(val["pose"])
        elif "pos" in val and "quat" in val:
            pos = np.asarray(val["pos"]).reshape(3)
            q   = np.asarray(val["quat"]).reshape(4)  # assume wxyz
            return pos, q
        else:
            return None, None

        if T.shape == (4, 4):
            Tw = ORBBEC_TO_WORLD @ T
            R, t = Tw[:3, :3], Tw[:3, 3]
            return t, rmat_to_quat_wxyz(R)
        return None, None

    T = np.asarray(val)
    if T.shape == (4, 4):
        Tw = ORBBEC_TO_WORLD @ T
        R, t = Tw[:3, :3], Tw[:3, 3]
        return t, rmat_to_quat_wxyz(R)

    return None, None

# ------------------ gripper helpers ------------------
def recording_root_from_traj(traj_path: str) -> str:
    # .../extracted_recording_xxx/robot_joint_states/robot_joint_states.npy -> .../extracted_recording_xxx
    d = os.path.dirname(traj_path)            # robot_joint_states
    root = os.path.dirname(d)                 # extracted_recording_xxx
    return root

def load_gripper_width_series(traj_path: str):
    """
    Load a time series of gripper widths from:
      - {root}/gripper_widths/widths.npy (shape [T] or [T,1])
      - {root}/gripper_widths/*.npy (each scalar or [1] -> stacked by filename sort)
      - {root}/gripper_widths/widths.csv|.txt (one value per line)
    Returns float array shape [T], dtype=float.
    """
    root = recording_root_from_traj(traj_path)
    gdir = os.path.join(root, "gripper_widths")
    if not os.path.isdir(gdir):
        logging.warning("gripper_widths dir not found at %s; gripper will stay at default.", gdir)
        return None

    # 1) widths.npy
    npy_file = os.path.join(gdir, "gripper_widths.npy")

    if os.path.isfile(npy_file):
        arr = np.load(npy_file, allow_pickle=True)
        arr = np.asarray(arr, dtype=float).reshape(-1)
        logging.info("Loaded gripper widths from %s (T=%d).", npy_file, arr.shape[0])
        return arr

    # 2) many *.npy
    npys = sorted(glob.glob(os.path.join(gdir, "*.npy")))
    if npys:
        vals = []
        for f in npys:
            v = np.load(f, allow_pickle=True)
            v = np.asarray(v, dtype=float).reshape(-1)
            if v.size == 0:
                continue
            if v.size > 1:
                logging.warning("File %s has multiple values; using first.", f)
            vals.append(float(v[0]))
        if vals:
            arr = np.asarray(vals, dtype=float)
            logging.info("Loaded %d gripper width samples from *.npy in %s.", arr.size, gdir)
            return arr

    # 3) CSV/TXT
    for base in ["widths.csv", "widths.txt"]:
        f = os.path.join(gdir, base)
        if os.path.isfile(f):
            try:
                vals = []
                with open(f, "r") as fh:
                    for line in fh:
                        line = line.strip()
                        if not line:
                            continue
                        vals.append(float(line.split(",")[0]))
                arr = np.asarray(vals, dtype=float)
                logging.info("Loaded gripper widths from %s (T=%d).", f, arr.size)
                return arr
            except Exception as e:
                logging.warning("Failed reading %s: %s", f, e)

    logging.warning("No usable gripper widths found in %s.", gdir)
    return None

def detect_ctrl_range(model, act_id):
    lo, hi = model.actuator_ctrlrange[act_id]
    if not np.isfinite(lo): lo = 0.0
    if not np.isfinite(hi): hi = 255.0
    return float(lo), float(hi)

def width_to_ctrl(width_series, lo, hi):
    """
    Convert gripper widths to actuator ctrl within [lo, hi].

    Cases:
      - Normalized [0..1]: scale directly to [lo, hi].
      - Command-like (max > 3): clamp to [lo, hi].
      - Otherwise (meters): map [GRIPPER_MIN_WIDTH_M, GRIPPER_MAX_WIDTH_M] -> [lo, hi].
    """
    w = np.asarray(width_series, dtype=float).reshape(-1)
    if w.size == 0:
        return None

    wmin, wmax = np.nanmin(w), np.nanmax(w)

    # Normalized 0..1 (with a little tolerance)
    if wmin >= -0.1 and wmax <= 1.1:
        u = lo + np.clip(w, 0.0, 1.0) * (hi - lo)
        logging.info("Treating gripper series as normalized [0..1]; scaled to [%.3f, %.3f].", lo, hi)
        return u

    # Raw command-like (e.g., 0..255)
    if wmax > 3.0:
        u = np.clip(w, lo, hi)
        logging.info("Treating gripper series as raw commands; clamped to [%.3f, %.3f].", lo, hi)
        return u

    # Meters -> command
    w_clamped = np.clip(w, GRIPPER_MIN_WIDTH_M, GRIPPER_MAX_WIDTH_M)
    u = (w_clamped - GRIPPER_MIN_WIDTH_M) / max(1e-9, (GRIPPER_MAX_WIDTH_M - GRIPPER_MIN_WIDTH_M))
    u = lo + u * (hi - lo)
    logging.info("Converted widths [m] to command using [%.3f, %.3f] -> [%.3f, %.3f].",
                 GRIPPER_MIN_WIDTH_M, GRIPPER_MAX_WIDTH_M, lo, hi)
    return u


def find_gripper_actuator(model):
    """Prefer actuator named 'actuator8_0'; otherwise find any actuator attached to tendon 'split_0'."""
    # 1) by explicit name
    act_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_ACTUATOR, "actuator8_0")
    if act_id >= 0:
        logging.info("Using gripper actuator 'actuator8_0' (id=%d).", act_id)
        return act_id

    # 2) by tendon name
    tend_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_TENDON, "split_0")
    if tend_id >= 0:
        # Walk actuators whose transmission is tendon and match trnid
        for a in range(model.nu):
            trntype = model.actuator_trntype[a]
            if trntype == mj.mjtTrn.mjTRN_TENDON:
                trnid = model.actuator_trnid[a, 0]
                if int(trnid) == int(tend_id):
                    logging.info("Using gripper actuator id=%d attached to tendon 'split_0'.", a)
                    return a

    logging.warning("No gripper actuator found ('actuator8_0' or tendon 'split_0').")
    return None

# ------------------ main ------------------
def main():
    # Load model from file path (no inline XML)
    logging.info("Loading model: %s", MJ_XML)
    model = mj.MjModel.from_xml_path(MJ_XML)
    data  = mj.MjData(model)

    # Load arm trajectory
    logging.info("Loading trajectory: %s", TRAJ_PATH)
    qrec = maybe_deg2rad(ensure_Tx7(np.load(TRAJ_PATH)))
    Tq = qrec.shape[0]
    arm_idx, arm_names = choose_arm_mapping(model)
    logging.info("Arm mapping: %s", list(zip(range(7), arm_names, arm_idx)))
    data.qpos[arm_idx] = qrec[0]
    data.qvel[:] = 0.0
    mj.mj_forward(model, data)

    # ----- camera rendering setup -----
    # pick output dir + resolution
    out_dir = os.path.join(recording_root_from_traj(TRAJ_PATH), "cam_renders")
    os.makedirs(out_dir, exist_ok=True)
    render_w, render_h = 120, 160
    renderer = mj.Renderer(model, width=render_w, height=render_h)

    # try named digit cams first; otherwise fall back to all cameras
    preferred = ["cam_left_digit", "cam_right_digit"]
    cam_info = []
    for name in preferred:
        cid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_CAMERA, name)
        if cid >= 0:
            cam_info.append((cid, name))

    if not cam_info:
        # enumerate all cameras if the preferred ones aren't present
        for cid in range(model.ncam):
            name = mj.mj_id2name(model, mj.mjtObj.mjOBJ_CAMERA, cid) or f"cam_{cid}"
            cam_info.append((cid, name))
        logging.info("Using all cameras: %s", [n for _, n in cam_info])
    else:
        logging.info("Using cameras: %s", [n for _, n in cam_info])

    frame_idx = 0
    save_every = 1   # save every Nth frame


    # Load gripper widths -> command
    widths = load_gripper_width_series(RECORDING_PATH)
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
    logging.info("Loading reconstructor poses: %s", RECON_PATH)
    try:
        recon = np.load(RECON_PATH, allow_pickle=True)
        recon = recon[-1]
        poses = []
        for i in range(len(recon)):
            entry = recon[i]
            payload = entry.get(RECON_KEY, None) if isinstance(entry, dict) else None
            if payload is None:
                poses.append((None, None)); continue
            p, q = parse_orbbec_pose(payload)
            poses.append((p, q))
        Tr = len(poses)
        logging.info("Loaded %d strawberry poses (key='%s').", Tr, RECON_KEY)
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

    # Find strawberry target
    def find_strawberry_body(model):
        candidates = []
        for b in range(model.nbody):
            name = mj.mj_id2name(model, mj.mjtObj.mjOBJ_BODY, b) or ""
            if "strawberry" in name.lower() or "berry" in name.lower():
                candidates.append(b)
        if not candidates:
            for g in range(model.ngeom):
                gname = mj.mj_id2name(model, mj.mjtObj.mjOBJ_GEOM, g) or ""
                if "strawberry" in gname.lower() or "berry" in gname.lower():
                    candidates.append(int(model.geom_bodyid[g]))
        if not candidates:
            logging.warning("No 'strawberry' body found. Will skip strawberry motion.")
            return None
        body_id = candidates[0]
        name = mj.mj_id2name(model, mj.mjtObj.mjOBJ_BODY, body_id)
        mocap_id = model.body_mocapid[body_id]
        if mocap_id >= 0:
            logging.info(f"Using mocap control for '{name}', mocap_id={mocap_id}.")
            return ("mocap", body_id, int(mocap_id), name)
        jadr = model.body_jntadr[body_id]
        jnum = model.body_jntnum[body_id]
        for k in range(jnum):
            j = jadr + k
            if model.jnt_type[j] == mj.mjtJoint.mjJNT_FREE:
                qadr = model.jnt_qposadr[j]
                logging.info(f"Using FREE-JOINT control for '{name}', qposadr={qadr}.")
                return ("free", body_id, int(qadr), name)
        logging.warning(f"Body '{name}' has neither mocap nor free joint; cannot move it programmatically.")
        return None

    strawberry = find_strawberry_body(model)

    frame_dt = 1.0 / TRAJ_RATE_HZ
    logging.info("Playback at %.3f Hz (%.3f s/frame).", TRAJ_RATE_HZ, frame_dt)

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
                    data.ctrl[act_id] = GRIPPER_DEFAULT_CMD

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
