"""Ship just a frozen arena to an existing SSH alias. Host credentials stay outside the package."""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import subprocess as sp
import tarfile
from arena import ROOT, FILES, verify


def bundle(game):
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w:gz") as tf:
        for relative in FILES[game] + ["deploy/experiments/arena.py", "deploy/experiments/guard.py"]:
            path = ROOT / relative
            if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(ROOT):
                raise ValueError(relative)
            tf.add(path, arcname="src/"+relative, recursive=False)
    return stream.getvalue()


def retrieve(ssh, work, stage, folder, game, start, count):
    receipt = folder/stage
    receipt.mkdir()
    for filename in ("games.jsonl.gz", "receipt.json", "monitor.jsonl"):
        path = f"{work}/{stage}/{filename}"
        digest = sp.check_output(ssh+["sha256sum "+path], timeout=45).split()[0].decode()
        body = sp.check_output(ssh+["cat "+path], timeout=180)
        if sha256(body).hexdigest() != digest:
            raise ValueError("Transfer incomplete")
        (receipt/filename).write_bytes(body)
    metrics = verify(game, start, count, receipt, stride=1 if stage == "pilot" else 128)
    (receipt/"verified.json").write_text(json.dumps(metrics, indent=2))
    print("verified", stage, metrics["games"], "games", flush=True)


def dispatch(ssh, folder, game, start, count, workers):
    if not 2 <= count <= 10000 or not 1 <= workers <= 36:
        raise ValueError("Out of bounds")
    folder.mkdir(mode=0o700)
    payload = bundle(game)
    (folder/"source.tar.gz").write_bytes(payload)
    digest = sha256(payload).hexdigest()
    work = sp.check_output(ssh+["set -eu; test -z \"$(ps -C Runner.Worker -o pid= || :)\"; "
                                "umask 077; mktemp -d /tmp/playlemma-XXXXXXXXXXXX"],
                           text=True, timeout=40).strip()
    if not re.fullmatch("/tmp/playlemma-[a-zA-Z0-9]{12}", work):
        raise RuntimeError("No safe remote directory")
    (folder/"work").write_text(work)
    prefix = f"set -eu; cd {work}; umask 077; "
    sp.run(ssh+[prefix+f"cat > pack.tgz; echo '{digest}  pack.tgz' | sha256sum -c -; tar -xzf pack.tgz"],
           input=payload, check=True, timeout=120)
    for stage, seed, size, n in (("pilot", start-16, 4, 2), ("trial", start, count, workers)):
        sp.run(ssh+[prefix+f"python3 -B src/deploy/experiments/guard.py {game} {seed} {size} {n} {stage}"],
               check=True, timeout=1280)
        retrieve(ssh, work, stage, folder, game, seed, size)
    # Retain the local source archive and verified results. Only remove our
    # exact private workspace after source and compressed results match.
    sp.run(ssh+[prefix+f"echo '{digest}  pack.tgz' | sha256sum -c -; cd /tmp; "
                f"rm -r -- {work}; test ! -e {work}"], timeout=30, check=True)
    print("remote batch removed", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("target")
    ap.add_argument("game", choices=FILES)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--socket")
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--count", type=int, required=True)
    ap.add_argument("--workers", type=int, required=True)
    args = ap.parse_args()
    if not re.fullmatch(r"[\w.][\w.@-]*", args.target):
        ap.error("invalid SSH target")
    opts = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
            "-o", "ForwardAgent=no", "-o", "ConnectTimeout=10"]
    if args.socket:
        opts.extend(["-F", "/dev/null", "-S", args.socket, "-o", "ProxyCommand=false"])
    dispatch(opts+[args.target], args.folder, args.game, args.start, args.count, args.workers)
