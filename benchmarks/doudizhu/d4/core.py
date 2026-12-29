"""Check the reference implementations before starting a D4 game."""
from functools import cache
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WORK = ROOT / "research/doudizhu/cache/d4"


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def encoded(data):
    return json.dumps(
        data, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode()


@cache
def v9():
    for name, want in json.loads((HERE / "v9-inputs.json").read_bytes()).items():
        check(digest(ROOT / name) == want, "unexpected V9 input: " + name)
    from engines.doudizhu import v9 as model

    check(model.available(), "V9 not available, fallback would invalidate the comparison")
    return model
