"""Audit the 3+6 PP45 field run from private artifacts and export only aggregate evidence."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from evolution import ROOT, cycle, history, league, policies, replicate, store, train, verify
from evolution.store import digest, read
from evolution.verify import same


def repeats(home):
    folder = home/"replicate-2"
    trial, result, lock = [read(folder/(k+".json")) for k in ("plan","result","freeze")]
    r2 = read(home/"rounds/000002/report.json")
    same(trial["source"], digest(r2), "training recipe source")
    for k in ("control","parent","recipe"):
        same(trial[k], r2[k], k)
    same(trial["candidate"], r2["selected"]["key"], "snapshot")
    same(trial["groups"], 6, "retraining count")
    same(trial["deals"], 1024, "audit size")
    same(result["plan"], digest(trial), "replication protocol")
    same(lock, dict(trial=digest(trial), training=result["training"], versions=result["versions"]), "replication freeze")
    same(trial["protocol"]["engine"], policies.engine_id(), "engine")
    counts = []
    with TemporaryDirectory() as td:
        tmp = Path(td)
        parent = trial["parent"]
        if parent != "deep":
            policies.register(tmp, policies.config(home, parent))
        for i in range(trial["groups"]):
            rows = verify.chunks(folder/f"train{i}")
            seeds = [r["seed"] for r in rows]
            store.assert_allocation(home, f"replicate-2:train:{i}", seeds)
            same(history.overlaps(home,seeds), [], "prior index")
            info = result["training"][i]
            same(len(rows), trial["train"], "training count")
            same(digest(rows), info["digest"], "training data")
            same(sum(league.check_game(r["seed"], r["game"], 0) for r in rows), info["steps"], "training replay")
            fit = train.train(tmp, rows, [], parent, trial["recipe"])
            same(read(folder/f"fit{i}.json"), dict(fit=fit, info=info), "fresh refit")
            same(result["versions"][i], {k:fit["versions"][k] for k in trial["arms"]}, "fresh versions")
            counts.append(fit["train"])
    rows = verify.chunks(folder/"test")
    seeds = [r["seed"] for r in rows]
    same(len(seeds), trial["deals"], "fresh deals")
    store.assert_allocation(home, "replicate-2:holdout", seeds)
    same(history.overlaps(home,seeds), [], "prior index")
    keys = [trial["control"], trial["candidate"], *[v[k] for v in result["versions"] for k in trial["arms"]]]
    same(len(set(keys)), 14, "distinct snapshots")
    for k in keys:
        policies.config(home, k)
    info = league.verify(rows, seeds, keys, trial["opponents"], "dev")
    same(dict(info, digest=digest(rows)), result["matches"], "fresh evaluation")
    same(replicate.summarize(rows, trial, result["versions"]), result["scores"], "crossed intervals")
    for r in rows[:2]:
        actual = league._pair((home, r["seed"], "audit", keys, trial["opponents"], cycle.LIMITS))
        same(actual["games"], r["games"], "uncached replication")
    return dict(recipe=trial["recipe"], parent=parent, source=trial["source"], snapshot=trial["candidate"],
                versions=result["versions"], training_positions=counts, opponents=trial["opponents"],
                training_games=sum(r["games"] for r in result["training"]), evaluation=info,
                seed=trial["seed"], draws=trial["draws"], scores=result["scores"], digest=digest(result))


def field(home):
    with store.coordinator(home):
        policies.prepare()
        hist = history.prepare(home)
        same(hist, read(home/"history.json"), "history")
        records = []
        for n in (1,2,3):
            folder = home/"rounds"/f"{n:06d}"
            audit = verify.check(home, folder, refit=True, rerun=2)
            plan, r = [read(folder/(k+".json")) for k in ("plan","report")]
            names = dict(r["fit"]["versions"], control=r["control"], parent=r["parent"])
            dev = {k:{m:r["dev"]["weighted"][v][m] for m in ("delta_win","delta_net")} for k,v in names.items()}
            records.append(dict(audit=audit, training=r["training"], fit=r["fit"], dev=dev,
                                selection=r["selected"]["name"], changes=r["cases"]["changes"],
                                timings=r["timing"], confirmation=r["confirm"], verdict=r["verdict"],
                                sizes=plan["counts"], parent=r["parent"], recipe=r["recipe"],
                                source=plan["source"]["url"], arena_inputs=len(r["external"]),
                                trigger=r["trigger"], start=r["start"], end=r["end"]))
        return dict(protocol=plan["protocol"], prior={k:hist[k] for k in ("scope","seeds","hands","omissions")},
                    rounds=records, replication=repeats(home))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--home", type=Path, default=ROOT/"evolution/cache/field")
    ap.add_argument("--write", action="store_true", help="create a new immutable aggregate snapshot")
    args = ap.parse_args()
    summary = field(args.home.resolve())
    target = Path(__file__).with_name("results.json")
    if args.write:
        with target.open("x") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False)
            f.write("\n")
    same(read(target), summary, "published evidence")
    print("OK", digest(summary))
