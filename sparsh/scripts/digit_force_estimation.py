from multiprocessing import Process
import os
from digit_interface import Digit
import numpy as np
from omegaconf import OmegaConf
import torch
import cv2
import time
import hydra
import threading

from clients.rpc_client import RPCClient


def demo(
    cfg, robot=None, digit=None, force_controller_parameters=None, run_model=False
):
    _GLOBAL_SEED = cfg.seed
    np.random.seed(_GLOBAL_SEED)
    torch.manual_seed(_GLOBAL_SEED)
    torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Instantiating model <{cfg.task._target_}>")
    task_name = cfg.experiment_name
    path_checkpoints = cfg.paths.output_dir + "/checkpoints/"
    eval_ckpts = sorted(os.listdir(path_checkpoints))
    eval_ckpts = [ckpt for ckpt in eval_ckpts if ckpt[-4:] == ".pth"]
    last_ckpt = eval_ckpts[-1]  # -3

    cfg.task.checkpoint_task = f"{path_checkpoints}/{last_ckpt}"
    model = hydra.utils.instantiate(cfg.task)
    print(f"Testing {task_name}  - {last_ckpt}")
    demo_partial = hydra.utils.instantiate(cfg.test.demo)
    demo = demo_partial(
        device=device,
        module=model,
        robot=robot,
        digit_sensors=digit,
        force_controller_parameters=force_controller_parameters,
    )

    demo.set_test_params(
        task=task_name,
        sensor=cfg.sensor,
        ckpt=last_ckpt,
        dataset_name=None,
        path_outputs=cfg.test.path_outputs,
        config=cfg,
    )

    if run_model:
        # helper to call run_model and log when it finishes
        def _run_and_report(demo_instance):
            demo_instance.run_model()
            print("*** Demo finished ***")

        # Spawn a completely separate process
        p = Process(
            target=_run_and_report,
            args=(demo,),
            daemon=True,
        )
        p.start()
        print("*** Demo running in background (non-blocking) ***")
    else:
        print("*** Demo initialized, not running model ***")
        return demo



def main():
    # Load the configuration
    cfg = OmegaConf.load("sparsh/config/force_estimation.yaml")
    robot = RPCClient("http://172.29.4.15:8079/RPC2")
    robot.call("set_guiding_mode", True)
    print("Initializing digit sensors...")
    serials = ["D20866", "D20955"]
    digits = []
    try:
        for serial in serials:
            digit = Digit(serial)
            digit.connect()
            digits.append(digit)
            print(f"Digit sensor ({serial}) connected successfully")
    except Exception as e:
        print(f"Warning: Failed to initialize digit sensor {serial}: {e}")
    force_controller_parameters = {
        "kp_slow": 0.0025,
        "kp_fast": 4,
        "kd": 0.001,
        "target_normal_max": 2 * (0.062 + 0.0042),
        "target_shear_mean": 2 * (0.03 + 0.0042),
        "target_shear_max": 2 * (0.25 + 0.03),
        "delta_error_threshold": 0.005,
        "delta_shear_error_threshold": 0.03,
        "error_threshold": 0.003,
    }
    force_controller = demo(
        cfg, robot, digits, force_controller_parameters, run_model=False
    )
    while True:
        tactile_images = force_controller.run_model()
        print(len(tactile_images))


if __name__ == "__main__":
    main()
