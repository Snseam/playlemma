"""Optional Linux x86_64 reference environment. Never changes the host interpreter."""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import tarfile
from urllib.request import urlopen
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[2] / "research/doudizhu/cache"
WHEELS = {
    "reference-numpy": ("numpy", "1.21.6", "a6be4cb0ef3b8c9250c19cc122267263093eee7edd4e3fa75395dfda8c17a8e2"),
    "numpy-ref": ("numpy", "2.3.5", "0d8163f43acde9a73c2a33605353a4f1bc4798745a8b1d73183b28e5b435ae28"),
    "onnxruntime-ref": ("onnxruntime", "1.23.2", "0f9b4ae77f8e3c9bee50c27bc1beede83f786fe1d52e99ac85aa8d65a01e9b77"),
}


def verified(path, digest, url=None):
    if path.is_file():
        data = path.read_bytes()
    elif url:
        with urlopen(url, timeout=120) as stream:
            data = stream.read(30 << 20)
    else:
        raise FileNotFoundError(path)
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"changed artifact {path}")
    if not path.exists():
        path.write_bytes(data)
    return data


def debian_data(data):
    if not data.startswith(b"!<arch>\n"):
        raise ValueError("expected Debian package")
    pos = 8
    while pos < len(data):
        header = data[pos:pos + 60]
        size = int(header[48:58])
        pos += 60
        if header.startswith(b'data.tar.'):
            return io.BytesIO(data[pos:pos + size])
        pos += size + (size % 2)
    raise ValueError("missing Debian data")


def prepare(download):
    staging = CACHE / 'codec'
    staging.mkdir(parents=True, exist_ok=True)
    legacy = CACHE / 'legacy'
    for name, spec in json.loads((HERE / "debian.json").read_text()).items():
        d = verified(staging / (name + ".deb"), spec["SHA256"],
                     "https://archive.debian.org/debian/" + spec["Filename"] if download else None)
        with tarfile.open(fileobj=debian_data(d)) as archive:
            for item in archive:
                if item.name.startswith(("./usr/lib/", "./usr/bin/")) and item.isfile():
                    target = legacy / item.name
                    target.parent.mkdir(exist_ok=True, parents=True)
                    target.write_bytes(archive.extractfile(item).read())
                    if item.mode & 0o111:
                        target.chmod(0o755)
                    if target.name.startswith("libffi.so.6."):
                        target.with_name('libffi.so.6').write_bytes(target.read_bytes())
                    if target.name.startswith("libmpdec.so.2."):
                        target.with_name('libmpdec.so.2').write_bytes(target.read_bytes())
    for name, (package, version, digest) in WHEELS.items():
        file = staging / (name + ".whl")
        url = None
        if not file.is_file() and download:
            with urlopen(f"https://pypi.org/pypi/{package}/{version}/json", timeout=30) as r:
                url = next(u["url"] for u in json.load(r)["urls"] if u["digests"]["sha256"] == digest)
        data = verified(file, digest, url)
        dest = legacy / "work" if name == "reference-numpy" else CACHE / "runtime"
        with ZipFile(io.BytesIO(data)) as z:
            for item in z.namelist():
                if not item.endswith("/") and "/tests/" not in item:
                    z.extract(item, dest)
    for name, digest in json.loads((HERE / "files.json").read_text()).items():
        path = CACHE / "references" / Path(name).name
        if not path.is_file() and (CACHE / 'fpdou.zip').is_file():
            path.parent.mkdir(exist_ok=True, parents=True)
            with ZipFile(io.BytesIO(verified(CACHE / "fpdou.zip",
                         "5e6f3d13d83b066261f31b8b55fb03701967e247b6e93e6d35e648742c6674dd"))) as z:
                path.write_bytes(z.read("fpdou/" + name))
        data = verified(path, digest)
        if name.endswith((".json", ".so")):
            (legacy / "work" / path.name).write_bytes(data)
    print("Verified and staged Linux reference files inside the task cache.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    prepare(parser.parse_args().download)
