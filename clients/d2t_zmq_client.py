"""
D2T ZeroMQ inference client — run this on the storage machine.

Sends a depth image to the D2T server and saves the predicted tactile image.

Usage:
    python clients/d2t_zmq_client.py

Configure via: clients/cfg/d2t_zmq_client.yaml
"""
import json
from pathlib import Path

import cv2
import numpy as np
import zmq
from omegaconf import OmegaConf


def load_depth(path: str) -> np.ndarray:
    p = Path(path)
    if p.suffix == ".npy":
        return np.load(p)
    else:
        img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise FileNotFoundError(f"Could not read image: {path}")
        return img


def main():
    repo_dir = Path(__file__).resolve().parents[1]
    args = OmegaConf.load(repo_dir / "clients/cfg/d2t_zmq_client.yaml")

    depth = load_depth(args.depth)

    ctx = zmq.Context()
    socket = ctx.socket(zmq.REQ)
    socket.connect(f"tcp://{args.host}:{args.port}")

    header = json.dumps({"shape": list(depth.shape), "dtype": str(depth.dtype)}).encode()
    socket.send_multipart([header, depth.tobytes()])

    out_header_bytes, array_bytes = socket.recv_multipart()
    out_header = json.loads(out_header_bytes)
    tactile = np.frombuffer(array_bytes, dtype=out_header["dtype"]).reshape(out_header["shape"])

    cv2.imwrite(args.out, cv2.cvtColor(tactile, cv2.COLOR_RGB2BGR))
    print(f"Saved predicted tactile image to: {args.out}")


if __name__ == "__main__":
    main()
