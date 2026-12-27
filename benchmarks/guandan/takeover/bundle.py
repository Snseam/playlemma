"""Reproducible allow-listed offline bundle; no account, network or SSH code."""
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
import tarfile

from benchmarks.guandan import run
from .arena import FREEZE, SOURCES, verify


def build():
    verify()
    entries = {name:name for name in SOURCES}
    entries['benchmarks/guandan/takeover/protocol.json'] = str(FREEZE.relative_to(run.ROOT))
    entries['deploy/experiments/arena.py'] = 'benchmarks/guandan/takeover/entry.py'
    hashes = {}
    stream = BytesIO()
    with tarfile.open(fileobj=stream, mode='w', format=tarfile.USTAR_FORMAT) as tar:
        for dest, source in sorted(entries.items()):
            src = run.ROOT/source
            if src.is_symlink() or not src.resolve().is_relative_to(run.ROOT) or not src.is_file():
                raise ValueError(source)
            body = src.read_bytes()
            name = 'src/'+dest
            info = tarfile.TarInfo(name)
            info.mode = 0o600
            info.size = len(body)
            tar.addfile(info, BytesIO(body))
            hashes[name] = sha256(body).hexdigest()
    package = gzip.compress(stream.getvalue(), compresslevel=9, mtime=0)
    with tarfile.open(fileobj=BytesIO(package)) as tf:
        expected = {p.name:sha256(tf.extractfile(p).read()).hexdigest() for p in tf}
        if hashes != expected:
            raise ValueError('archive differs from sources')
    return package, dict(sha256=sha256(package).hexdigest(), bytes=len(package),
                         frozen=run.digest(FREEZE), members=hashes)


if __name__ == '__main__':
    out = Path(sys.argv[1])
    archive, manifest = build()
    path = out/'gd108-takeover.tar.gz'
    receipt = out/'gd108-takeover.json'
    if path.exists() or receipt.exists():
        if path.read_bytes() != archive or json.loads(receipt.read_text()) != manifest:
            raise ValueError('saved bundle differs')
    else:
        with path.open('xb') as f:
            f.write(archive)
        run.write_json(receipt, manifest)
    print(path, len(manifest['members']), manifest['bytes'], manifest['sha256'])
