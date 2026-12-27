"""Check the sanitized PP45 snapshot, including frozen model inputs, offline.

In the full archive, verifies all entries in projects/pp45/SHA256SUMS.json.
In the slim GitHub checkout (before hydrating offloaded benchmark archives),
pass --core (or let default mode verify core runtime + source files) and use
scripts/fetch_assets.py to restore the full 2,628-file archive for --full.
"""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1] / "projects" / "pp45"
CORE_DATA = {
    "compact_data/small-5.bin",
    "compact_data/v8-6.bin",
    "v11_data/selected/filter.npz",
    "v11_data/selected/player.json",
    "v12_data/imit/e7.bin",
    "v12_data/paired-k48/protocol.json",
    "v12_data/roller/e11.bin",
}
CORE_SUFFIXES = (".py", ".cpp", ".hpp")


def is_core(name: str) -> bool:
    return name in CORE_DATA or name.endswith(CORE_SUFFIXES)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--core", action="store_true", help="Verify core PP45 source and runtime weights only")
    mode.add_argument("--full", action="store_true", help="Require and verify all archived PP45 files")
    args = parser.parse_args(argv)

    manifest = json.loads((ROOT / "SHA256SUMS.json").read_text(encoding="utf-8"))
    if not manifest:
        sys.exit("Empty manifest")

    targets = {k: v for k, v in manifest.items() if is_core(k)} if args.core else manifest
    failures = []
    missing_archive = []
    verified = 0

    for name, digest in targets.items():
        path = ROOT / name
        if path.is_symlink() or not path.resolve().is_relative_to(ROOT):
            failures.append(f"Unsafe path {name}")
            continue
        if not path.is_file():
            if not args.full and not args.core and not is_core(name):
                missing_archive.append(name)
                continue
            failures.append(f"Missing file {name}")
            continue
        with path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != digest:
                failures.append(f"Changed file {name}")
                continue
        verified += 1

    if failures:
        sys.exit("\n".join(failures))
    if args.core:
        print(f"PP45 core SHA-256 OK ({verified} files)")
    elif missing_archive:
        print(
            f"PP45 core + present SHA-256 OK ({verified} files verified; "
            f"{len(missing_archive)} offloaded archive files not hydrated — "
            f"run `python3 scripts/fetch_assets.py fetch --group pp45-models --group pp45-archive` for --full)"
        )
    else:
        print(f"PP45 SHA-256 OK ({verified} files)")


if __name__ == "__main__":
    main()
