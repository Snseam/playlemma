"""Post-hoc V8.2 development. Replay all branches that V8.2 could possibly change."""
import argparse
from contextlib import contextmanager
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
from time import monotonic
from unittest.mock import patch

from benchmarks.doudizhu import paired, v7_lock
from benchmarks.doudizhu.v8 import base_match as base, ceiling, league
from projects.doudizhu.rules import deal

HERE = league.HERE / "v82"


@contextmanager
def candidate():
    with patch.object(base.guarded,"Policy",ceiling.Policy), patch.object(
            base.play,"AuctionPolicy",ceiling.AuctionPolicy):
        yield


def may_change(row, side):
    record = row["pair"][side]
    if any(record["changes"].get(k) for k in ("finish","locked_multiplier")):
        return True
    # A voluntary hand-off is the only new forced action. Test every original
    # candidate view where it could be legal, including non-interventions.
    state = deal(row["seed"])
    for i in record["bids"]:
        state = state.step(i)
    for i in record["actions"]:
        if side and state.turn != state.landlord and state.target is not None:
            v = state.actor()
            if any(len(m.cards)==len(v.hand) for m in v.actions):
                if ceiling.constraints(v)[1]=="handoff":
                    return True
        state = state.step(i)
    return False


def develop(mode, folder, stop, deadline):
    raw = gzip.decompress((base.DIR/(mode+".jsonl.gz")).read_bytes())
    if sha256(raw).hexdigest()!=json.loads((base.DIR/(mode+".json")).read_bytes())["games_sha256"]:
        raise ValueError("wrong sample")
    rows = list(map(json.loads,raw.splitlines()))
    path = HERE / (mode+"-dev.jsonl.gz")
    stats = HERE / (mode+"-dev.json")
    started = monotonic()
    if folder:
        folder.mkdir(exist_ok=True)
        dest = folder / (mode+".jsonl")
        with candidate(), dest.open("x",buffering=1) as out:
            for r in rows:
                league.alive(stop,deadline)
                if os.getloadavg()[0]>24:
                    raise SystemExit("host busy")
                for side in (0,1):
                    if may_change(r,side):
                        g = base.leg(r["seed"],side,mode)
                        print(json.dumps([r["seed"],side,g],separators=(",",":")),file=out)
        branches = dest.read_bytes()
    else:
        branches = gzip.decompress(path.read_bytes())
    replay = iter(map(json.loads,branches.splitlines()))
    dw, dn = [], []
    changes = reruns = 0
    for r in rows:
        win = net = 0
        for side,g in enumerate(r["pair"]):
            if not may_change(r,side):
                continue
            seed,team,fresh = next(replay)
            if (seed,team) != (r["seed"],side) or fresh["bids"]!=g["bids"]:
                raise ValueError("different matchup")
            reruns += 1
            changes += g["actions"] != fresh["actions"]
            if g["landlord"] is not None:
                a,b = [(1-2*side)*x["scores"][g["landlord"]] for x in (g,fresh)]
                win += int(b>0)-int(a>0)
                net += b-a
            r["pair"][side]=fresh
        dw.append(win/2)
        dn.append(net/2)
    if next(replay,None) is not None:
        raise ValueError("extra branches")
    result = base.check(rows,mode)
    result.pop("mean_us_candidate_opponent")
    report = dict(mode=mode, source_sha256=sha256(raw).hexdigest(), branch_sha256=sha256(branches).hexdigest(),
                  policy_sha256=v7_lock.digest(Path(ceiling.__file__)), replayed=reruns,
                  unchanged_by_construction=2*len(rows)-reruns, changed_games=changes,
                  delta_wp=paired._estimate(dw), delta_net=paired._estimate(dn), stats=result)
    if folder:
        HERE.mkdir(exist_ok=True)
        with path.open("xb") as f:
            f.write(gzip.compress(branches,mtime=0))
        with stats.open("x") as f:
            f.write(paired.dumps(dict(report,seconds=round(monotonic()-started,3))))
    else:
        old = json.loads(stats.read_bytes())
        old.pop("seconds")
        if old!=report:
            raise ValueError("different development data")
    print(paired.dumps(report))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=base.FIRST)
    p.add_argument("--folder",type=Path)
    p.add_argument("--stop",type=Path)
    p.add_argument("--deadline",type=int)
    args = p.parse_args()
    signal.alarm(240)
    league.verify()
    if json.loads((base.DIR/"protocol.json").read_bytes())!=base.protocol():
        raise ValueError("different base protocol")
    develop(args.mode,args.folder,args.stop,args.deadline)
