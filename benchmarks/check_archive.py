"""Check the sanitized PP45 snapshot, including the frozen model inputs, offline."""
from hashlib import file_digest
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1] / "projects" / "pp45"


def main():
    manifest = json.loads((ROOT / "SHA256SUMS.json").read_text(encoding="utf-8"))
    failures = []
    for name, digest in manifest.items():
        path = ROOT / name
        if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(ROOT):
            failures.append(f"Missing or unsafe file {name}")
            continue
        with path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != digest:
                failures.append(f"Changed file {name}")
    if failures or not manifest:
        sys.exit("\n".join(failures) or "Empty manifest")
    print(f"PP45 SHA-256 OK ({len(manifest)} files)")


if __name__ == "__main__":
    main()
