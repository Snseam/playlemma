"""Fill only missing, pinned V14 data in a private disposable git archive."""

import argparse
from hashlib import sha256
from pathlib import Path

from benchmarks.backend.doudizhu import require
from benchmarks.backend.external_audit import regular_file
from benchmarks.backend.inventory import PP, ROOT
from benchmarks.backend.v14_replay import baseline, sha


def stage(assets):
    require(not (ROOT / ".git").exists() and ROOT != assets.resolve(), "use a disposable archive")
    pending = {}
    for name, pin in baseline()[0].items():
        dest = ROOT / name
        require(
            name.startswith(PP) and dest.resolve() == dest and dest.is_relative_to(ROOT), "V14 path"
        )
        if dest.exists():
            require(dest.is_file() and sha(dest) == pin, "V14 archive input")
            continue
        require(dest.suffix in (".json", ".npz"), "V14 missing tracked file")
        with regular_file(assets, name) as stream:
            data = stream.read()
        require(sha256(data).hexdigest() == pin, "V14 local input")
        pending[dest] = data
    for dest, data in pending.items():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("xb") as stream:
            stream.write(data)
    return len(pending)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    print(stage(parser.parse_args().assets))
