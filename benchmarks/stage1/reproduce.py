"""Regenerate the historical report, equilibrium profiles and academy data without overwriting evidence."""
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
MATH = ROOT / "research/pp45"
BANK = ROOT / "academy/pp45"


def run(script, *args):
    return subprocess.check_output([sys.executable, "-B", str(script), *args], cwd=ROOT)


def compare(data, file):
    if data != file.read_bytes():
        raise ValueError(f"Reproduction differs for {file.relative_to(ROOT)}")
    print("Identical", file.relative_to(ROOT), flush=True)


def main():
    here = Path(__file__).resolve().parent
    compare(run(here / "review.py"), here / "review.md")
    with TemporaryDirectory() as tmp:
        run(BANK / "train.py", "generate", "--output", tmp)
        for filename in ("questions.jsonl", "answers.jsonl", "manifest.json"):
            compare((Path(tmp) / filename).read_bytes(), BANK / "data" / filename)
    sys.path.insert(0, str(MATH))
    from experiment import render, run as solve
    profiles = {}
    results = solve(profiles, rebuild=True)
    compare(render(profiles).encode(), MATH / "profiles.json")
    compare(render(results).encode(), MATH / "results.json")


if __name__ == "__main__":
    main()
