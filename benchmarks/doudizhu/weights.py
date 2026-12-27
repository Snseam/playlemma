"""Fetch explicitly requested, hash-pinned data into an ignored local cache."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[1] / "research/doudizhu/cache"
REV = "57b3914046c2a0877016b8b8830fd07cf5b0ba08"
HASHES = json.loads((HERE / "douzero_files.json").read_text())


def read_checked(name: str) -> bytes:
    expected = HASHES[name]
    path = CACHE / name
    if not path.exists():
        raise FileNotFoundError("缺少外部权重。请先运行 python -m benchmarks.doudizhu.weights")
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"wrong digest for {name}")
    return data


def fetch(onnx=False):
    CACHE.mkdir(parents=True, exist_ok=True)
    for name, digest in HASHES.items():
        if not onnx and name.endswith(".onnx"):
            continue
        path = CACHE / name
        if not path.exists():
            group, role = name.split("-")
            folder = "models_onnx" if name.endswith(".onnx") else "checkpoints"
            url = (f"https://huggingface.co/palemoky/douzero-baselines/resolve/{REV}/"
                   f"{folder}/douzero_{group}/{role}")
            with urlopen(url, timeout=50) as response:
                data = response.read(8 << 20)
            if sha256(data).hexdigest() != digest:
                raise ValueError(f"download rejected for {name}")
            path.write_bytes(data)
        read_checked(name)
        print("verified", name, digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", action="store_true")
    fetch(parser.parse_args().onnx)
