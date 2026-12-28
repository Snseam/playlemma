"""Content-addressed game releases. Only source snapshots or trusted bundles enter here."""
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from urllib.parse import urlsplit
import urllib.request

DEPLOY = Path(__file__).resolve().parent
ROOT = DEPLOY.parent
GAMES = ("pp45", "guandan", "doudizhu")
LOCK = DEPLOY / "requirements.lock"
GD_LOCK = "deploy/gd_inference.json"
GD_INPUTS = json.loads((ROOT / GD_LOCK).read_bytes())
PP45 = "projects/pp45/"
PP_INFERENCE = ("evolution/__init__.py", "evolution/store.py", "evolution/policies.py",
                "evolution/pp_publish.py", "evolution/publication.py", "evolution/pp_policy.py")
PP_EXTRA = (
    "v12_data/formal-strict/protocol.json", "v12_data/formal-pure/protocol.json",
    "v13_data/weights.json", "v13_data/fast/report.json", "v13_data/fast/best.npz",
)
PP45_DATA = (
    "compact_data/small-5.bin", "compact_data/v8-6.bin",
    "v11_data/selected/filter.npz", "v11_data/selected/player.json",
    "v12_data/imit/e7.bin", "v12_data/paired-k48/protocol.json",
    "v12_data/roller/e11.bin",
)
NATIVE = (".py", ".cpp", ".hpp")
STATIC = (".js", ".mjs", ".html", ".css", ".svg", ".webp", ".png", ".ico",
          ".jpg", ".jpeg", ".woff2", ".woff", ".webmanifest")
SKIP = {"__pycache__", "cache", "node_modules", "tests", "reports", "benchmarks",
        "experiments", "archive", "results", "logs", "runs", "checkpoints", "training"}
MAX_BYTES = 256 << 20
DIGEST = re.compile(r"[a-f0-9]{64}")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    """Commit a complete manifest or state in a single rename."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(canonical(value) + b"\n")
    os.replace(tmp.name, path)


def group(name):
    """Return the component that owns this allowlisted path, or None to exclude it."""
    path = PurePosixPath(name)
    parts = path.parts
    if (not parts or name != path.as_posix() or path.is_absolute() or "\\" in name
            or any(p.startswith(".") or ":" in p for p in parts)):
        return None
    if name in ("Makefile", "requirements.txt", "LICENSE", "THIRD_PARTY_NOTICES.md"):
        return "common"
    if name in PP_INFERENCE:
        return "pp45"
    if name == "evolution/ddz_policy.py":
        return "doudizhu"
    if name in ("evolution/gd_policy.py", "evolution/gd_native.py", GD_LOCK) or name in GD_INPUTS:
        return "guandan"
    if parts[0] == "wheels" and len(parts) == 2 and re.fullmatch(
            r"numpy-2\.3\.5-cp312-cp312-[\w.]+\.whl", path.name):
        return "common"
    if len(parts) < 2 or parts[0] not in ("services", "adapters", "academy", "engines", "projects"):
        return None
    if name.startswith(PP45):
        leaf = name[len(PP45):]
        if name.endswith(NATIVE) and not parts[2].startswith("v14") and "cache" not in parts:
            return "pp45"
        return "pp45" if leaf in PP45_DATA + PP_EXTRA else None
    if any(p in SKIP for p in parts):
        return None
    if path.name.startswith(("test_", "experiment.")) or path.name.endswith("_test.py"):
        return None
    if not name.endswith(NATIVE + (".json", ".jsonl", ".txt", ".csv", ".bin", ".npz",
                                    ".md") + STATIC):
        return None
    owner = re.split(r"[.-]", parts[1], maxsplit=1)[0]
    if owner in GAMES:
        return owner
    return "common" if parts[0] != "projects" else None


def check_file(root, name, expected=None):
    path = root / name
    if not path.is_file() or path.is_symlink() or path.resolve() != root.resolve() / name:
        raise ValueError(f"缺失文件或不安全路径 {name}")
    if path.stat().st_size > MAX_BYTES:
        raise ValueError(f"超过发布包大小限制 {name}")
    actual = sha(path)
    if expected is not None and actual != expected:
        raise ValueError(f"SHA-256 校验失败 {name}，需要 {expected}")
    return actual


def validate(root, key, files):
    if key == "common":
        required = ["Makefile", "requirements.txt", "services/server.py"]
        required += ["services/static/" + name for name in
                     ("index.html", "app.js", "style.css", "prof.svg")]
    else:
        required = [f"adapters/{key}.py"] if f"adapters/{key}/__init__.py" not in files else []
        if not any(n.startswith(f"projects/{key}/") and n.endswith(".py") for n in files):
            raise ValueError(f"缺少 projects/{key}/ 下的游戏源码")
        if key == "pp45":
            required += [PP45 + n for n in PP45_DATA]
            if files.keys() & set(PP_INFERENCE) or any(PP45 + n in files for n in PP_EXTRA):
                required += list(PP_INFERENCE) + [PP45 + n for n in PP_EXTRA]
            required += ["academy/pp45/data/" + leaf for leaf in
                         ("manifest.json", "answers.jsonl", "questions.jsonl")]
        if key == "guandan" and (GD_LOCK in files or files.keys() & GD_INPUTS.keys()):
            if files.get(GD_LOCK) != sha(ROOT / GD_LOCK) or any(
                    files.get(name) != expected for name, expected in GD_INPUTS.items()):
                raise ValueError("掼蛋推理清单不完整或与冻结版本不符")
            required += ["evolution/gd_policy.py", "evolution/gd_native.py"]
    missing = [name for name in required if name not in files]
    if missing:
        raise ValueError("缺少 " + "、".join(missing))
    if key == "pp45":
        bank = "academy/pp45/data/"
        hashes = read(root / bank / "manifest.json")["hashes"]
        for leaf in ("answers.jsonl", "questions.jsonl"):
            if hashes[leaf] != files[bank + leaf]:
                raise ValueError(f"PP45 题库校验失败 {leaf}")
    if key == "common":
        reqs = [s.strip() for s in (root / "requirements.txt").read_text().splitlines()
                if s.strip() and not s.lstrip().startswith("#")]
        if reqs != ["numpy==2.3.5"]:
            raise ValueError("requirements.txt 与 deploy/requirements.lock 不一致")
        for name, value in files.items():
            if name.startswith("wheels/") and value not in LOCK.read_text():
                raise ValueError(f"未锁定的 wheel {name}")


def from_tree(key):
    """PP45 is a frozen archive. Do not traverse the experimental worktrees."""
    files = {}
    for top in ("services", "adapters", "engines", "academy", "projects"):
        base = ROOT / top
        if top == "projects":
            if key in ("common", "pp45"):
                continue
            base /= key
        for current, subdirs, leaves in os.walk(base):
            subdirs[:] = [d for d in subdirs if d not in SKIP and not d.startswith(".")
                          and (d not in GAMES or d == key)]
            for leaf in leaves:
                if leaf in {"README.md", "REPORT.md", "results.json"}:
                    continue
                name = (Path(current) / leaf).relative_to(ROOT).as_posix()
                if group(name) == key:
                    files[name] = check_file(ROOT, name)
    inference = {"guandan": ("evolution/gd_policy.py", "evolution/gd_native.py"),
                 "doudizhu": ("evolution/ddz_policy.py",)}
    if key in inference:
        for name in inference[key]:
            files[name] = check_file(ROOT, name)
    if key == "common":
        for name in ("Makefile", "requirements.txt", "LICENSE", "THIRD_PARTY_NOTICES.md"):
            if name in ("Makefile", "requirements.txt") or (ROOT / name).is_file():
                files[name] = check_file(ROOT, name)
    if key == "pp45":
        archive = read(ROOT / PP45 / "SHA256SUMS.json")
        for name in sorted(set(PP45_DATA) | {n for n in archive if n.endswith(NATIVE)}):
            if group(PP45 + name) != key or not DIGEST.fullmatch(archive.get(name, "")):
                raise ValueError(f"PP45 清单无效 {name}")
            files[PP45 + name] = check_file(ROOT, PP45 + name, archive[name])
    validate(ROOT, key, files)
    return ROOT, files


def manifest(parts):
    components = {key: digest(files) for key, (_, files) in parts.items()}
    return dict(format=1, release=digest(components), components=components,
                files={n: h for _, files in parts.values() for n, h in files.items()})


def verify(root, release=None):
    meta = read(root / "release.json")
    if not isinstance(meta, dict) or not isinstance(meta.get("files"), dict):
        raise ValueError("release.json 无效")
    parts = {"common": (root, {})}
    for name, value in meta["files"].items():
        owner = group(name)
        if not owner or not isinstance(value, str) or not DIGEST.fullmatch(value):
            raise ValueError(f"清单路径或摘要无效 {name}")
        parts.setdefault(owner, (root, {}))[1][name] = check_file(root, name, value)
    if len(parts) < 2 or manifest(parts) != meta or (release and release != meta["release"]):
        raise ValueError("版本或组件摘要与锁定值不符")
    for key, (_, files) in parts.items():
        validate(root, key, files)
    for path in root.rglob("*"):
        name = path.relative_to(root).as_posix()
        if path.is_symlink() or (path.is_file() and name not in meta["files"]
                                 and name != "release.json" and "cache" not in path.relative_to(root).parts):
            raise ValueError(f"发现清单外文件 {name}")
    return parts


def assemble(parts, root):
    root.mkdir(parents=True)
    for base, files in parts.values():
        for name, expected in files.items():
            target = root / name
            target.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(base / name, target)
            check_file(root, name, expected)
    write(root / "release.json", manifest(parts))


def pack(args, games, temp):
    parts = {key: from_tree(key) for key in ["common", *games]}
    if args.with_pp_inference:
        if "pp45" not in parts:
            raise ValueError("--with-pp-inference 需要包含 pp45")
        files = parts["pp45"][1]
        archive = read(ROOT / PP45 / "SHA256SUMS.json")
        for name in PP_INFERENCE:
            files[name] = check_file(ROOT, name)
        for name in PP_EXTRA:
            files[PP45 + name] = check_file(ROOT, PP45 + name, archive[name])
        validate(ROOT, "pp45", files)
    if args.with_gd_inference:
        if "guandan" not in parts:
            raise ValueError("--with-gd-inference 需要包含 guandan")
        files = parts["guandan"][1]
        files[GD_LOCK] = check_file(ROOT, GD_LOCK)
        for name, expected in GD_INPUTS.items():
            files[name] = check_file(ROOT, name, expected)
    root = temp / "app"
    assemble(parts, root)
    if args.with_wheels or args.wheel_dir:
        wheel_dir = root / "wheels"
        wheel_dir.mkdir()
        command = [sys.executable, "-I", "-B", "-m", "pip", "download", "--disable-pip-version-check",
                   "--require-hashes", "--only-binary=:all:", "--no-deps", "-r", str(LOCK), "-d", str(wheel_dir)]
        if args.wheel_platform:
            arch = args.wheel_platform.removeprefix("linux-")
            command += ["--platform", "manylinux_2_28_" + arch, "--implementation", "cp",
                        "--python-version", "3.12", "--abi", "cp312"]
        if args.wheel_dir:
            command += ["--no-index", "--find-links", str(Path(args.wheel_dir).resolve())]
        elif args.offline:
            raise ValueError("--offline --with-wheels 需要 --wheel-dir 本机 wheel 目录")
        subprocess.run(command, check=True, stdout=sys.stderr)
        for path in wheel_dir.glob("*.whl"):
            parts["common"][1]["wheels/" + path.name] = sha(path)
        write(root / "release.json", manifest(parts))
    verify(root)
    output = Path(args.output).expanduser().absolute()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as stream:
        with tarfile.open(mode="w|", fileobj=stream) as archive:
            for name in ["release.json", *sorted(manifest(parts)["files"])]:
                entry = tarfile.TarInfo(name)
                entry.size = (root / name).stat().st_size
                with (root / name).open("rb") as content:
                    archive.addfile(entry, content)
    result = dict(bundle=str(output), sha256=sha(output), bytes=output.stat().st_size,
                  release=manifest(parts)["release"], games=games)
    if args.sign_key:
        signature = str(output) + ".sig"
        with open(signature, "xb") as sig:
            subprocess.run(["openssl", "dgst", "-sha256", "-sign", args.sign_key, str(output)],
                           stdout=sig, check=True)
        result["signature"] = signature
    return result


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        raise ValueError("请指定 HTTPS 发布包的最终地址，拒绝跳转")


def unpack(args, temp):
    """Authenticate bytes before parsing. Never trust tar link, mode or owner metadata."""
    if not args.sha256 and not args.public_key:
        raise ValueError("--bundle 需要可信的 --sha256 或 --public-key 与 --signature")
    url = urlsplit(args.bundle)
    if url.scheme:
        if args.offline or url.scheme != "https" or not url.hostname or url.username:
            raise ValueError("联网安装只接受 HTTPS，--offline 只接受本地包")
        source = urllib.request.build_opener(NoRedirect).open(args.bundle, timeout=30)
    else:
        source = Path(args.bundle).expanduser().open("rb")
    package = temp / "package.tar.gz"
    with source, package.open("xb") as raw:
        while chunk := source.read(1 << 20):
            if raw.tell() + len(chunk) > MAX_BYTES:
                raise ValueError("发布包过大")
            raw.write(chunk)
    if args.sha256 and sha(package) != args.sha256:
        raise ValueError("发布包 SHA-256 校验失败")
    if args.public_key:
        subprocess.run(["openssl", "dgst", "-sha256", "-verify", args.public_key,
                        "-signature", args.signature, str(package)], check=True, stdout=sys.stderr)
    root = temp / "import"
    root.mkdir()
    total = 0
    with tarfile.open(package, mode="r|gz") as archive:
        for i, entry in enumerate(archive):
            name = entry.name
            total += entry.size
            if (not entry.isfile() or entry.issparse() or total > MAX_BYTES or i >= 4096
                    or entry.size < 0 or (name != "release.json" and group(name) is None)):
                raise ValueError(f"拒绝不安全或超限的归档文件 {name}")
            path = root / name
            path.parent.mkdir(exist_ok=True, parents=True)
            with archive.extractfile(entry) as content, path.open("xb") as out:
                shutil.copyfileobj(content, out)
    return verify(root)
