"""Freeze V8.2 before a fresh paired evaluation against HyperDou and a V8.1 ablation."""
import argparse
from contextlib import contextmanager
from hashlib import sha256
import gzip
import json
import os
from pathlib import Path
import signal
from time import monotonic
from unittest.mock import patch

from benchmarks.doudizhu import paired, v7, v7_lock
from benchmarks.doudizhu.v8 import base_match as base, ceiling, ceiling_dev, league
from projects.doudizhu.rules import deal

DIR = ceiling_dev.HERE
LOCK = DIR / "protocol.json"
START = dict(fixed=86000001, bid123=86010001)
SIZE = 768


def protocol():
    files = [Path(x) for x in (__file__, ceiling.__file__, ceiling_dev.__file__)]
    return dict(candidate="V8.2", opponent="HyperDou-Net v1.0", first=START,
                deals_per_mode=SIZE, paired_legs=2,
                parent=v7_lock.digest(base.DIR/"protocol.json"),
                source_sha256={f.name:v7_lock.digest(f) for f in files},
                dev_sha256={m:v7_lock.digest(DIR/(m+"-dev.json")) for m in START},
                criterion="Same two per-mode gates, draws, swap, bids and budget as base/protocol.json. "
                          "Never extend or pool. Report even if negative.",
                paired_secondary="V8.2 minus V8.1 on these exact deals vs same opponent. "
                        "Replay old policy only if mandatory action differs along new trajectory. "
                        "Whole-deal two-game mean changes with 1.96-SE intervals. No earlier claims change.")


@contextmanager
def trial():
    with patch.object(base,"FIRST",START),patch.object(base,"N",SIZE),patch.object(base,"DIR",DIR):
        with ceiling_dev.candidate():
            yield


def divergence(row,side):
    """The earliest point at which V8.1 forces a different action, if one exists."""
    current = row["pair"][side]
    state = deal(row["seed"])
    for i in current["bids"]:
        state = state.step(i)
    for step,i in enumerate(current["actions"]):
        if int(state.turn != state.landlord) == side and len(state.actions())>1:
            v = state.actor()
            # All V8.2 changes require a V7/V8.1 forced trump or finish.
            if any(len(m.cards)==len(v.hand) or m.kind in ("bomb","rocket") for m in v.actions):
                allowed, reason = v7.lines(v)
                if reason in ("locked_multiplier","finish") and i not in allowed:
                    if ceiling.constraints(v)[1] not in ("defer","handoff"):
                        raise ArithmeticError("unexplained change")
                    return step, allowed[0]
        state = state.step(i)
    return None


def ablate(mode,folder,stop,deadline):
    with trial():
        data = gzip.decompress((DIR/(mode+".jsonl.gz")).read_bytes())
        if sha256(data).hexdigest()!=json.loads((DIR/(mode+".json")).read_bytes())["games_sha256"]:
            raise ValueError("changed evaluation")
        rows = list(map(json.loads,data.splitlines()))
        base.check(rows,mode)
    output = DIR/(mode+"-v81.jsonl.gz")
    report = DIR/(mode+"-delta.json")
    t = monotonic()
    if folder:
        path = folder/(mode+"-v81.jsonl")
        with path.open("x",buffering=1) as f:
            for row in rows:
                league.alive(stop,deadline)
                if os.getloadavg()[0]>24:
                    raise SystemExit("host busy")
                for side in (0,1):
                    if divergence(row,side) is not None:
                        g = base.leg(row["seed"],side,mode)
                        print(json.dumps([row["seed"],side,g],separators=(",",":")),file=f)
        raw = path.read_bytes()
    else:
        raw = gzip.decompress(output.read_bytes())
    records = iter(map(json.loads,raw.splitlines()))
    dw, dn = [], []
    for row in rows:
        w = points = 0
        for side, new in enumerate(row["pair"]):
            change = divergence(row,side)
            if change is None:
                continue
            step, forced = change
            seed,role,old = next(records)
            if (seed != row["seed"] or role != side or old["bids"] != new["bids"] or
                    old["actions"][:step+1]!=new["actions"][:step]+[forced]):
                raise ValueError("counterfactual prefix differs")
            base.leg(seed,side,mode,old)
            a,b = [(1-2*side)*g["scores"][g["landlord"]] for g in (old,new)]
            w += int(b>0)-int(a>0)
            points += b-a
        dw.append(w/2)
        dn.append(points/2)
    if next(records,None) is not None:
        raise ValueError("unexpected branch")
    result = dict(replayed=len(raw.splitlines()), games=2*len(rows), replay_sha256=sha256(raw).hexdigest(),
                  net_change=paired._estimate(dn), win_change=paired._estimate(dw))
    if folder:
        with output.open("xb") as f:
            f.write(gzip.compress(raw,mtime=0))
        with report.open("x") as f:
            f.write(paired.dumps(dict(result,seconds=round(monotonic()-t,3))))
    else:
        stored=json.loads(report.read_bytes())
        stored.pop("seconds")
        if result != stored:
            raise ValueError("changed delta")
    print(paired.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("freeze","run","archive","delta","check"))
    parser.add_argument("mode",choices=START,nargs="?")
    parser.add_argument("--folder",type=Path)
    parser.add_argument("--stop",type=Path)
    parser.add_argument("--deadline",type=int)
    args = parser.parse_args()
    signal.alarm(600)
    league.verify()
    if json.loads((base.DIR/"protocol.json").read_bytes()) != base.protocol():
        raise ValueError("base evaluation changed")
    if args.task=="freeze":
        with LOCK.open("x") as f:
            f.write(paired.dumps(protocol()))
        print("protocol",v7_lock.digest(LOCK))
    if json.loads(LOCK.read_bytes())!=protocol():
        raise ValueError("changed trial protocol")
    with trial():
        if args.task=="run":
            base.run(args.mode,args.folder,args.stop,args.deadline,False)
        elif args.task in ("archive","check"):
            base.report(args.mode,args.folder if args.task=="archive" else None)
    if args.task in ("delta","check"):
        ablate(args.mode,args.folder if args.task=="delta" else None,args.stop,args.deadline)
