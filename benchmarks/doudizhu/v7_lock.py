"""Freeze an independent V7 pure-play comparison before the first formal deal."""
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "benchmarks/doudizhu"
LOCK = HERE / "v7_evidence/protocol.json"
FIRST = 82000001
SCHEDULE = {"ResNet": 1024, "PerfectDou": 1024, "FPDou-score": 1024, "FPDou-winrate": 2048}


def rivals(seed):
    if 81000000 <= seed < 82000000:
        return list(SCHEDULE)
    names = [k for k, n in SCHEDULE.items() if FIRST <= seed < FIRST+n]
    if not names:
        raise ValueError("seed outside the registered series")
    return names


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def manifest():
    files = [
        "projects/doudizhu/rules.py", "engines/doudizhu/player.py", "engines/doudizhu/proof.py",
        "deploy/experiments/guard.py",
    ]
    files += ["benchmarks/doudizhu/" + f for f in (
        "weights.py", "douzero_files.json", "douzero.py", "residual.py", "open_weights.py",
        "hyper.py", "fpdou.py", "perfect.py", "v7.py", "v7_lock.py", "championship.py",
        "codec/prepare.py", "codec/worker.py", "codec/files.json", "codec/debian.json", "paired.py")]
    return dict(candidate="V7 (HyperDou-Net v1.0 BF16 + public DDZ54 tactical constraints)",
                first=FIRST, consecutive_deal_counts=SCHEDULE, games_per_deal=2,
                development_range=[81000000, 81999999],
                contract="DDZ54-call-v1, seat seed%3 bids one, others pass. Exchange sides.",
                action_space="Full DDZ54, except both sides against PerfectDou use the intersection "
                             "with the official specific_map. No substitution or omitted games.",
                metric="Mean of team win indicators and mean of signed DDZ54 team points per deal.",
                inference="Per comparison 1.96 x sample SD of deal means / sqrt(deals). "
                          "Lower bounds must exceed 50% AND zero. No interim decisions, no extension, "
                          "no adjustment for multiple groups. Require all four tests for overall pass.",
                compute="No equal time constraint. 1 thread per process, <=16 processes, "
                        "1200 s per batch. Policy latency includes cold start and IPC.",
                sha256={f: digest(ROOT / f) for f in files})


def verify(runner=None):
    expected = manifest()
    if expected != json.loads(LOCK.read_text()):
        raise ValueError("protocol changed since registration")
    if runner and digest(runner) != expected["sha256"]["benchmarks/doudizhu/championship.py"]:
        raise ValueError("unexpected runner")


if __name__ == "__main__":
    if not LOCK.exists():
        LOCK.parent.mkdir(parents=True, exist_ok=True)
        with LOCK.open("x") as f:
            json.dump(manifest(), f, indent=2)
            f.write("\n")
    verify()
    print("protocol", digest(LOCK))
