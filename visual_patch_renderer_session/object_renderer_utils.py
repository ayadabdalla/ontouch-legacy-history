import logging
import mujoco as mj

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