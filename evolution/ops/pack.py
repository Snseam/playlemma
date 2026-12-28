"""Build a Linux release from an explicit file list. No participant database or macOS libraries."""
import argparse
from hashlib import sha256
from pathlib import Path
import sqlite3
import tarfile
from tempfile import TemporaryDirectory

from evolution import PP, ROOT, gd_native, history, policies, status, store


def inputs():
    files = {ROOT / n for n in ("deploy/requirements.lock", "LICENSE", "THIRD_PARTY_NOTICES.md")}
    files.add(ROOT / gd_native.MANIFEST)
    files.update(ROOT / name for name in gd_native.verify())
    app = ROOT/"evolution"
    files.update(app.glob("*.py"))
    files.update(app.glob("*.md"))
    files.update(app/"static"/n for n in ("index.html", "arena.js", "arena.css",
                                          "gd.html", "gd.css", "gd.js", "ddz.html", "ddz.css", "ddz.js"))
    files.add(ROOT / "projects/doudizhu/rules.py")
    files.add(ROOT / "engines/doudizhu/compact.json")
    files.update(ROOT / "engines/doudizhu" / (name + ".py") for name in
                 ("compact", "endplay", "player", "proof", "worlds"))
    for src in ("projects/guandan", "engines/guandan"):
        files.update(p for p in (ROOT/src).glob("*.py") if not p.name.startswith("test_"))
    files.update(app/"ops"/n for n in (
        "pack.py", "bootstrap.py", "README.md", "arena.nginx", "playlemma.service", "playlemma-tables.service",
        "playlemma-watch.service", "playlemma-watch.timer", "playlemma-renew.service",
        "playlemma-gd.service", "playlemma-gd.timer", "playlemma-ddz.service", "playlemma-ddz.timer",
        "playlemma-renew.timer"))
    files.update(PP/n for n in policies.engine_files() if n != "policy")
    for folder in ("compute", "v10"):
        files.update(p for p in (PP/folder).iterdir() if p.suffix in (".py", ".cpp", ".hpp", ".h"))
    files.update(ROOT/n for n in history._inventory()[2])
    for batch in ("dev-a", "dev-b"):
        files.add(ROOT/"benchmarks/pp45_league"/batch/"games.jsonl")
    for p in sorted(files):
        if (not p.is_file() or p.is_symlink() or p.resolve() != p or "cache" in p.relative_to(ROOT).parts
                or p.suffix in {".key",".env",".pem",".token",".sqlite3",".so",".dylib"}):
            raise ValueError(f"unsafe input: {p.name}")
        yield p


def export(home, target):
    rows = []
    for p in sorted((home/"rounds").glob("[0-9]*")):
        if not (p/"done.json").is_file():
            raise ValueError("finish the local round before exporting")
        report = store.read(p/"report.json")
        if store.read(p/"done.json")["report"] != store.digest(report):
            raise ValueError("incorrect report digest")
        rows.append(status.summary(report))
    # Only aggregate results go into the website. No game logs, ids, hands or credentials.
    store.save(target/"lab.json", list(reversed(rows)))
    # Preserve spent attempts and block reuse of synthetic deals in the new installation.
    with sqlite3.connect((home/"league.sqlite3").resolve().as_uri()+"?mode=ro",uri=True) as db:
        seeds = [s for s, in db.execute("SELECT seed FROM draws WHERE tag NOT LIKE 'arena:%' "
                                        "AND tag NOT LIKE 'room-private:%' ORDER BY seed")]
        locks = list(db.execute("SELECT id,lock FROM attempts ORDER BY id"))
    store.save(target/"spent.json", dict(seeds=seeds, attempts=locks))


def pack(output, home):
    with TemporaryDirectory() as tmp:
        stage = Path(tmp)
        export(home, stage)
        inputs_map = {str(p.relative_to(ROOT)):p for p in inputs()}
        inputs_map.update({"baseline/"+p.name:p for p in stage.iterdir()})
        hashes = {name:sha256(p.read_bytes()).hexdigest() for name,p in inputs_map.items()}
        manifest = stage/"SHA256SUMS"
        manifest.write_text("".join(f"{hashes[name]}  {name}\n" for name in sorted(hashes)))
        inputs_map[manifest.name] = manifest
        with tarfile.open(output, "x:gz") as archive:
            for name, p in sorted(inputs_map.items()):
                meta = tarfile.TarInfo(name)
                meta.size = p.stat().st_size
                meta.mode = 0o644
                with p.open("rb") as f:
                    archive.addfile(meta,f)
        print("release",sha256(manifest.read_bytes()).hexdigest()[:16])
        print("archive",sha256(output.read_bytes()).hexdigest(),output.stat().st_size,"bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--home",type=Path,default=ROOT/"evolution/cache/field")
    args=parser.parse_args()
    pack(args.output,args.home)
