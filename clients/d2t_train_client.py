"""
D2T training client — run this on the storage machine.

Sends a training config to the GPU server and streams training logs
to the terminal in real time.

Usage:
    python clients/d2t_train_client.py

Configure via: clients/cfg/d2t_train_client.yaml
"""
import time
from pathlib import Path

from omegaconf import OmegaConf
import zmq

repo_dir = Path(__file__).resolve().parents[1]


def main():
    args = OmegaConf.load(repo_dir / "clients/cfg/d2t_train_client.yaml")

    train_cfg_path = repo_dir / args.train_config
    config_yaml = train_cfg_path.read_text()

    ctx = zmq.Context()

    # Subscribe before sending REQ so we don't miss early log lines
    sub = ctx.socket(zmq.SUB)
    sub.connect(f"tcp://{args.host}:{args.log_port}")
    sub.setsockopt(zmq.SUBSCRIBE, b"log")
    sub.setsockopt(zmq.SUBSCRIBE, b"done")
    time.sleep(0.2)  # let subscription propagate

    req = ctx.socket(zmq.REQ)
    req.connect(f"tcp://{args.host}:{args.cmd_port}")
    req.send_string(config_yaml)
    reply = req.recv_string()

    if reply == "busy":
        print("Server is already running a training job.")
        return
    print(f"Server replied: {reply} — streaming logs ...\n")

    while True:
        topic, msg = sub.recv_multipart()
        if topic == b"done":
            print(f"\nTraining finished: {msg.decode()}")
            break
        print(msg.decode())


if __name__ == "__main__":
    main()
