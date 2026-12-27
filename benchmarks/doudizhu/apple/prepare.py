"""Rebuild a disposable, read-only PerfectDou guest on an already equipped Apple Silicon Mac.

Needs the user's existing Virtualization.framework, Rosetta for Linux, Swift,
mke2fs, and the pinned local LinuxKit kernel. Neither starts Docker nor installs tools.
"""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import platform
import shutil
import subprocess
import tarfile
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from benchmarks.doudizhu.apple.bridge import KERNEL, ROOT
from benchmarks.doudizhu.codec.prepare import WHEELS, debian_data, verified
from benchmarks.doudizhu.open_weights import bundle

HERE = Path(__file__).resolve().parent
BUSYBOX = "https://deb.debian.org/debian/pool/main/b/busybox/busybox-static_1.35.0-4+deb12u1+b1_arm64.deb"
ORT = "https://files.pythonhosted.org/packages/1b/9e/f748cd64161213adeef83d0cb16cb8ace1e62fa501033acdd9f9341fff57/onnxruntime-1.23.2-cp312-cp312-macosx_13_0_arm64.whl"


def deb(root, data):
    links = []
    with tarfile.open(fileobj=debian_data(data)) as archive:
        for item in archive:
            if not item.name.startswith(("./usr/lib/", "./lib/", "./lib64/", "./usr/bin/python3.7",
                                         "./bin/busybox")):
                continue
            if ".." in Path(item.name).parts:
                raise ValueError("unsafe Debian member")
            dest = root/item.name
            if item.isfile():
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(archive.extractfile(item).read())
                dest.chmod(item.mode & 0o755)
            elif item.issym() and dest.name != "sitecustomize.py":
                links.append((dest, item.linkname))
    return links


def prepare(directory, download):
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise ValueError("macOS arm64 only")
    if not KERNEL.is_file() or not all(shutil.which(x) for x in ("swiftc", "mke2fs", "codesign")):
        raise ValueError("missing optional guest tools")
    ROOT.mkdir(exist_ok=True, parents=True)
    directory.mkdir(exist_ok=True, parents=True)
    host, image = directory/"PlayCodec", directory/"worker.ext4"
    if host.exists() or image.exists():
        raise FileExistsError("refusing to overwrite an existing codec")

    def artifact(name, digest, url):
        return verified(ROOT/name, digest, url if download else None)

    with TemporaryDirectory(dir=directory) as tmp:
        guest = Path(tmp)
        for part in ("proc", "dev", "rosetta", "run", "sys", "work", "tmp"):
            (guest/part).mkdir()
        links = deb(guest, artifact("busybox.deb", "732c9135564fc71337e0e05fb4da4d11e6c28c1834bce3e405e575afef2a52f5", BUSYBOX))
        for name, spec in json.loads((HERE/"debian.json").read_text()).items():
            links.extend(deb(guest, artifact(name+".deb", spec["SHA256"],
                                             "https://archive.debian.org/debian/"+spec["Filename"])))
        for dest, target in links:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.symlink_to(target)
        wheel = artifact("reference-numpy.whl", WHEELS["reference-numpy"][2],
                         "https://files.pythonhosted.org/packages/6d/ad/ff3b21ebfe79a4d25b4a4f8e5cf9fd44a204adb6b33c09010f566f51027a/numpy-1.21.6-cp37-cp37m-manylinux_2_12_x86_64.manylinux2010_x86_64.whl")
        with ZipFile(io.BytesIO(wheel)) as z:
            for name in z.namelist():
                if name.startswith(("numpy/", "numpy.libs/")) and "/tests/" not in name:
                    z.extract(name, guest/"work")
        manifest = json.loads((HERE.parent/"codec/files.json").read_text())
        for path in manifest:
            if path.endswith((".so", ".json")):
                (guest/"work"/Path(path).name).write_bytes(bundle(path))
        shutil.copyfile(HERE.parent/"codec/worker.py", guest/"work/worker.py")
        shutil.copy(HERE/"init", guest/"init")
        subprocess.run(["mke2fs", "-t", "ext4", "-q", "-d", guest, image, "144M"],
                       timeout=45, check=True)
    with ZipFile(io.BytesIO(artifact("ort-mac.whl", "b8f029a6b98d3cf5be564d52802bb50a8489ab73409fa9db0bf583eabb7c2321", ORT))) as z:
        z.extractall(directory/"mac")
    subprocess.run(["swiftc", "-module-cache-path", ROOT/"modules", HERE/"DiskHost.swift", "-o", host],
                   timeout=120, check=True)
    subprocess.run(["codesign", "-s", "-", "--entitlements", HERE/"codec.plist", host],
                   timeout=20, check=True)
    print("guest", sha256(image.read_bytes()).hexdigest())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--download", action="store_true")
    args = cli.parse_args()
    prepare(ROOT, args.download)
