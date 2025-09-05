import logging
import mujoco as mj
from mujoco.viewer import launch
import tacto
from omegaconf import OmegaConf
import logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


def main():
    cfg_path = ""
    cfg = OmegaConf.load(cfg_path)
    digits = tacto.Sensor(**cfg.tacto, background=None)
    mj_xml_model_path =''
    model = mj.MjModel.from_xml_path(mj_xml_model_path)
    data = mj.MjData(model)
    model.opt.timestep = 0.001
    options = mj.MjvOption()
    scene = mj.MjvScene(model, maxgeom=1000)
    context = mj.MjrContext(model, mj.mjtFontScale.mjFONTSCALE_150)
    camera = mj.MjvCamera()
    mj.mj_step(model, data)

if __name__ == "__main__":
    main()