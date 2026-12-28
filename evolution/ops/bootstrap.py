"""Initialize a fresh site with retired synthetic deals, without importing local users."""
from pathlib import Path
import sys

from evolution import ROOT, history, policies, runtime, store


def setup(home):
    with store.coordinator(home):
        policies.prepare()
        baseline = ROOT/"baseline"
        prior = store.read(baseline/"spent.json")
        with store.registry(home) as db:
            if not (home/"lab.json").exists():
                if db.execute("SELECT 1 FROM draws LIMIT 1").fetchone():
                    raise RuntimeError("refusing to merge a live registry")
                db.executemany("INSERT INTO draws VALUES (?,?,'lab',?)",
                               ((s,store.signature(s),i) for i,s in enumerate(prior["seeds"])))
                db.executemany("INSERT INTO attempts(id,lock) VALUES(?,?)",prior["attempts"])
                store.seal(home/"lab.json",store.read(baseline/"lab.json"))
        hist = history.prepare(home)
        store.seal(home/"history.json",hist)
        print("PP45", policies.engine_id(), "prior", hist["seeds"], "champion",runtime.status(home)["champion"])


if __name__=="__main__":
    setup(Path(sys.argv[1]).resolve())
