"""Finite offline batch on an otherwise idle Linux CI machine. No daemon changes."""
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess as sp
import sys
import time

ROOT = Path.cwd()
IMAGE = "sha256:1881c05f01b230414fa4b1fc23f0ac4890a34d1ebdfddbf8e06324dc0bf02ff3"


def snapshot():
    names = [n.strip() for n in sp.check_output(["ps", "-eo", "comm="], timeout=5).splitlines()]
    with open("/proc/meminfo") as file:
        mem = next(int(x.split()[1])//1024 for x in file if x.startswith("MemAvailable:"))
    with open("/proc/stat") as file:
        ticks = list(map(int, file.readline().split()[1:9]))
    return dict(at=round(time.monotonic(), 2), workers=names.count(b"Runner.Worker"),
                listeners=names.count(b"Runner.Listener"), available=mem, disk=shutil.disk_usage(ROOT).free//2**20,
                load=round(os.getloadavg()[0], 2), busy=sum(ticks)-ticks[3]-ticks[4], total=sum(ticks))


def blocked(info, mem):
    return (info["workers"] or not info["listeners"] or info["available"] < mem+1900
            or info["disk"] < 1024 or (ROOT / "STOP").exists())


def execute(game, seed, count, workers, tag):
    if (ROOT.parent != Path("/tmp") or not re.fullmatch(r"playlemma-[a-zA-Z0-9]{12}", ROOT.name)
            or game not in ("guandan", "doudizhu") or tag not in ("pilot", "trial")
            or not 1 <= workers <= min(36, os.cpu_count()-2) or not 2 <= count <= 10000):
        raise ValueError("Invalid batch parameters")
    mem = 384*workers+256
    before = snapshot()
    if blocked(before, mem) or before["load"] > os.cpu_count()/3:
        raise SystemExit("Host busy before launch")
    result = ROOT / tag
    result.mkdir(mode=0o700)
    cid = result/"id"
    cmd = ["docker", "run", "--rm", "--pull=never", "--network=none", "--read-only", "--cap-drop=ALL",
           "--security-opt=no-new-privileges", "--user", f"{os.getuid()}:{os.getgid()}", "--cidfile", str(cid),
           "--name", ROOT.name+"-"+tag, "--cpus", str(workers), "--cpu-shares", "64", "--pids-limit=128",
           "--memory", f"{mem}m", "--tmpfs", "/tmp:rw,size=128m", "-v", f"{ROOT}/src:/job:ro",
           "-v", f"{result}:/out:rw", "-w", "/job", IMAGE, "timeout", "-k", "3", "1200", "nice", "-n", "16",
           "python", "-B", "-u", "deploy/experiments/arena.py", "run", game, str(seed), str(count), "/out",
           "--workers", str(workers)]
    start = time.monotonic()
    with (result/"monitor.jsonl").open("x", buffering=1) as log:
        print(json.dumps(before), file=log)
        p = sp.Popen(cmd)
        try:
            while p.poll() is None:
                now = snapshot()
                print(json.dumps(now), file=log)
                if blocked(now, mem) or time.monotonic()-start > 1220:
                    raise SystemExit("Yielding to CI/resource limit")
                time.sleep(.8)
            if p.returncode:
                raise SystemExit(f"Container returned {p.returncode}")
            print(json.dumps(snapshot()), file=log)
        finally:
            if p.poll() is None:
                # Only stop the exact container allocated to this job.
                identifier = cid.read_text().strip() if cid.exists() else ""
                if re.fullmatch("[0-9a-f]{64}", identifier):
                    sp.run(["docker", "stop", "--time=3", identifier], timeout=12, check=True)
                else:
                    p.terminate()
                p.wait(timeout=15)


if __name__ == "__main__":
    def stop(*_):
        raise SystemExit("Interrupted")
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)
    kind, first, deals, cpus, phase = sys.argv[1:]
    execute(kind, int(first), int(deals), int(cpus), phase)
