"""
D2T training server — run this on the GPU machine.

Receives a training config from the client, runs training, and streams
log output back in real time over a ZMQ PUB socket.

Usage:
    python servers/d2t_train_server.py

Configure via: servers/cfg/d2t_train_server.yaml

Sockets:
    REP on cmd_port  — receives YAML config string, replies "started" or "busy"
    PUB on log_port  — publishes log lines (topic: b"log") and completion (topic: b"done")
"""
import sys
import threading
from io import StringIO
from pathlib import Path

from omegaconf import OmegaConf
import zmq

repo_dir = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo_dir / "D2T" / "scripts"))
import train_unet  # noqa: E402  (imported after sys.path patch)


class _ZMQStream:
    """Stdout/stderr replacement that publishes lines to a ZMQ PUB socket."""

    def __init__(self, socket, orig):
        self._socket = socket
        self._orig = orig
        self._buf = StringIO()

    def write(self, msg):
        self._orig.write(msg)  # keep local echo
        self._orig.flush()
        if msg.strip():
            self._socket.send_multipart([b"log", msg.rstrip().encode()])

    def flush(self):
        self._orig.flush()


_training_lock = threading.Lock()


def _train(config_yaml: str, pub_socket) -> None:
    cfg_dir = repo_dir / "D2T" / "cfg"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = cfg_dir / "train_unet.yaml"
    cfg_path.write_text(config_yaml)

    orig_out, orig_err = sys.stdout, sys.stderr
    zmq_stream = _ZMQStream(pub_socket, orig_out)
    sys.stdout = sys.stderr = zmq_stream

    try:
        train_unet.main()
        pub_socket.send_multipart([b"done", b"ok"])
    except Exception as e:
        pub_socket.send_multipart([b"done", f"error: {e}".encode()])
    finally:
        sys.stdout, sys.stderr = orig_out, orig_err
        _training_lock.release()


def main():
    args = OmegaConf.load(repo_dir / "servers/cfg/d2t_train_server.yaml")

    ctx = zmq.Context()
    rep = ctx.socket(zmq.REP)
    rep.bind(f"tcp://*:{args.cmd_port}")
    pub = ctx.socket(zmq.PUB)
    pub.bind(f"tcp://*:{args.log_port}")

    print(f"D2T train server ready — cmd:{args.cmd_port}  log:{args.log_port}")

    while True:
        config_yaml = rep.recv_string()

        if not _training_lock.acquire(blocking=False):
            rep.send_string("busy")
            continue

        rep.send_string("started")
        threading.Thread(target=_train, args=(config_yaml, pub), daemon=True).start()


if __name__ == "__main__":
    main()
