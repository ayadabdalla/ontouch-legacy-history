"""
D2T ZeroMQ inference server — run this on the GPU machine.

Loads a UNet checkpoint and serves depth-to-touch predictions over a
ZMQ REP socket. Receives depth images as raw numpy bytes and returns
predicted tactile images the same way.

Usage:
    python servers/d2t_zmq_server.py

Configure via: servers/cfg/d2t_zmq_server.yaml
"""
import json
from pathlib import Path

import numpy as np
import zmq
from omegaconf import OmegaConf

from D2T.inference.unet_inference import UNetInference


def main():
    repo_dir = Path(__file__).resolve().parents[1]
    args = OmegaConf.load(repo_dir / "servers/cfg/d2t_zmq_server.yaml")

    print(f"Loading checkpoint: {args.checkpoint}")
    inferencer = UNetInference(args.checkpoint)
    print(f"Model ready: {inferencer}")

    ctx = zmq.Context()
    socket = ctx.socket(zmq.REP)
    socket.bind(f"tcp://*:{args.port}")
    print(f"Listening on port {args.port} ...")

    while True:
        # Receive: [header JSON bytes, array bytes]
        header_bytes, array_bytes = socket.recv_multipart()
        header = json.loads(header_bytes)
        depth = np.frombuffer(array_bytes, dtype=header["dtype"]).reshape(header["shape"])

        tactile = inferencer.predict_numpy(depth)  # (H, W, 3) uint8

        out_header = json.dumps({"shape": list(tactile.shape), "dtype": str(tactile.dtype)}).encode()
        socket.send_multipart([out_header, tactile.tobytes()])


if __name__ == "__main__":
    main()
