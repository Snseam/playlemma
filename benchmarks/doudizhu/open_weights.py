"""Pinned research files for V7, FPDou and PerfectDou. Never unpickle weights."""
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re
import json
from urllib.parse import urlencode
from urllib.request import urlopen
from zipfile import ZipFile

from benchmarks.doudizhu.weights import CACHE

HD_REV = "df1e16ebd09de7054aa8a0fac233fa84932fc71f"
HD_URL = f"https://huggingface.co/ysyms/HyperDou/resolve/{HD_REV}/hyperdou_net_v1.0_bf16.pt"
FP_ID = "12NyPl7aOivItoPMnNei2A-F0KMHVsa-U"
FP_URL = "https://drive.google.com/uc?export=download&id=" + FP_ID
DIGESTS = {
    "hd-net.pt": "1d83b2e712c660ac5bacb5602fb879327f90e38f343d007ed433382817e7a672",
    "fpdou.zip": "5e6f3d13d83b066261f31b8b55fb03701967e247b6e93e6d35e648742c6674dd",
}
PD_SHA = {
    "landlord": "f0b7d00830416be5d99972199efc196261e1e7bb8337601ae5e4b0fbf937991c",
    "landlord_down": "c7c19f44961dc2c9614b6f9261bc803fbc9e4fc7131f6df2d7b00bbc380562e2",
    "landlord_up": "74a8e25e01916272e3473161226cb6d4ef7b83fdd0a7305dccc73d0d66ae0b42",
}


@lru_cache(maxsize=2)
def checked(name):
    path = CACHE / name
    if not path.is_file():
        raise FileNotFoundError("请先运行 python -m benchmarks.doudizhu.open_weights")
    data = path.read_bytes()
    if sha256(data).hexdigest() != DIGESTS[name]:
        raise ValueError(f"changed data in {name}")
    return data


@lru_cache(maxsize=16)
def bundle(path):
    manifest = json.loads((Path(__file__).parent / "codec" / "files.json").read_text())
    filename = CACHE / "references" / Path(path).name
    if filename.is_file():
        data = filename.read_bytes()
    else:
        with ZipFile(BytesIO(checked("fpdou.zip"))) as z:
            data = z.read("fpdou/" + path)
    if sha256(data).hexdigest() != manifest[path]:
        raise ValueError("incorrect reference artifact")
    return data


def fetch():
    CACHE.mkdir(parents=True, exist_ok=True)
    for name, url in (("hd-net.pt", HD_URL), ("fpdou.zip", FP_URL)):
        path = CACHE / name
        if not path.exists():
            with urlopen(url, timeout=120) as r:
                data = r.read(80 << 20)
            if name == "fpdou.zip" and not data.startswith(b"PK"):
                params = dict(re.findall(rb'<input[^>]+name="([^"]+)"[^>]+value="([^"]+)"', data))
                if params.get(b"id") != FP_ID.encode() or b"confirm" not in params:
                    raise ValueError("public FPDou download unavailable")
                with urlopen("https://drive.usercontent.google.com/download?" + urlencode(params),
                             timeout=120) as r:
                    data = r.read(80 << 20)
            if sha256(data).hexdigest() != DIGESTS[name]:
                raise ValueError("unexpected download for " + name)
            path.write_bytes(data)
        checked(name)
        print(name, DIGESTS[name])
    for role, digest in PD_SHA.items():
        data = bundle(f"baselines/perfectdou/{role}.onnx")
        if sha256(data).hexdigest() != digest:
            raise ValueError("unexpected PerfectDou weight")
        path = CACHE / f"pd-{role}.onnx"
        if not path.exists():
            path.write_bytes(data)
        if path.read_bytes() != data:
            raise ValueError("different PerfectDou file")
        print(role, digest)


if __name__ == "__main__":
    fetch()
