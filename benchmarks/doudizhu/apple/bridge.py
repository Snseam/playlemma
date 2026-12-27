"""Only the PerfectDou worker's transport changes. Keep its model, IPC and action decoder."""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

from benchmarks.doudizhu import perfect
from benchmarks.doudizhu.open_weights import CACHE

ROOT = CACHE / "codec"
KERNEL = Path("/Applications/Docker.app/Contents/Resources/linuxkit/kernel")


class Guest(perfect.Codec):
    def __init__(self):
        if sha256(KERNEL.read_bytes()).hexdigest() != "6747bf2ef8eebe6d5b0c45278b55b8f91524e671597a4553523b8ece6af5d9bb":
            raise ValueError("different local Linux kernel")
        sys.path.insert(0, str(ROOT / "mac"))
        import onnxruntime
        if onnxruntime.__version__ != "1.23.2":
            raise ValueError("different runtime")
        self.process = subprocess.Popen([ROOT/"PlayCodec", KERNEL, ROOT/"worker.ext4"],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        for _ in range(16):
            line = self.process.stdout.readline()
            if line.strip() == b"ready":
                return
            if not line:
                break
        self.close()
        raise ValueError("guest not ready")

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            self.process.wait(timeout=5)
        self.process.stdin.close()
        self.process.stdout.close()
