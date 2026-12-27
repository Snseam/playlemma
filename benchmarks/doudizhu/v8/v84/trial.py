"""One pre-registered development batch. V8.3 vs V8.4, shared bid123."""
from dataclasses import asdict
import json
from pathlib import Path
import sys
from time import perf_counter_ns, time
from unittest.mock import patch

from benchmarks.doudizhu import paired, v7_lock
from benchmarks.doudizhu.v8 import base_match as base, ceiling, certified
from benchmarks.doudizhu.v8.v83 import trial as previous
from benchmarks.doudizhu.v8.v84 import pilot, search
from projects.doudizhu.rules import deal

DIR = Path(__file__).resolve().parent
LOCK = DIR / "protocol.json"
FIRST, N, FULL = 88000001, 512, 4


def protocol():
    files = [Path(__file__), Path(search.__file__), Path(pilot.__file__), DIR/"pilot.json"]
    return dict(first=FIRST, deals=N, full_pairs_at_start=FULL, mode="bid123",
                parent=v7_lock.digest(previous.LOCK),
                files={p.name:v7_lock.digest(p) for p in files},
                design="Development only. V8.3 and V8.4 each vs original HyperDou-Net v1.0. "
                       "Mirror each deal, shared bid123. No tuning, pooling or extension. "
                       "Sole change: require an immediate finish on a verified hostile split "
                       "at a deferred lead with more than twelve unseen cards.",
                method="Full V8.3 inference, log each deferrable finish until first proof. "
                       "Full V8.4 inference on every proof and first four pairs. Other paths "
                       "identical by induction. Log extra search time and all affected actions.",
                endpoints="Means of paired legs per deal with 1.96 SE, draws half and zero. "
                          "Report flip and net deltas, recovered wins, forfeited doubles, proof "
                          "coverage. Lower win bound >0 and net >=0 required for improvement. "
                          "Zero events or zero variance do not imply equivalence.",
                deadline=pilot.END, budget="Mac nice 19, single process/thread. 320s or gate "
                                          "cap or deadline minus 80s. No remote jobs.")


def verify():
    previous.verify()
    if protocol()!=json.loads(LOCK.read_bytes()):
        raise ValueError("changed protocol")


def permit(root):
    if ((root/"STOP").exists() or time()>=pilot.END-80
            or json.loads((root/"gate.json").read_bytes())["action"]!="run"):
        raise SystemExit("closed")


def inspect(seed, side, g):
    state = deal(seed)
    for i in g["bids"]:
        state = state.step(i)
    events = []
    for step, i in enumerate(g["actions"]):
        if side==int(state.turn!=state.landlord):
            v = state.actor()
            if (len(v.actions)>1 and any(m.cards==v.hand for m in v.actions)
                    and ceiling.constraints(v)[1]=="defer"):
                row = dict(step=step, old=i, delayed=v.actions[i].cards!=v.hand,
                           lead=v.target is None, pool=sum(v.counts)-len(v.hand))
                events.append(row)
                if search.eligible(v):
                    start = perf_counter_ns()
                    proof = search.certificate(v)
                    row["search_ns"] = perf_counter_ns()-start
                    if proof:
                        w, hypothesis, points = proof
                        row.update(new=w.finish, witness=asdict(w), hands=hypothesis.hands,
                                   points=points)
                        break
        state = state.step(i)
    return events


def pair(seed):
    with patch.object(base.play,"AuctionPolicy",certified.AuctionPolicy):
        control = [base.leg(seed,side,"bid123") for side in range(2)]
    events, reruns = [], []
    for side, g in enumerate(control):
        rows = inspect(seed,side,g)
        events.append(rows)
        trigger = rows[-1] if rows and "new" in rows[-1] else None
        if trigger or seed<FIRST+FULL:
            with patch.object(base.play,"AuctionPolicy",search.AuctionPolicy):
                new = base.leg(seed,side,"bid123")
            want = g["actions"] if not trigger else g["actions"][:trigger["step"]]+[trigger["new"]]
            if new["bids"]!=g["bids"] or new["actions"]!=want:
                raise ArithmeticError("unexplained difference")
            reruns.append(new)
        else:
            reruns.append(None)
    return dict(seed=seed,control=control,events=events,reruns=reruns)


def run(root):
    out = root/"doudizhu"/"v84"
    out.mkdir(exist_ok=True)
    path = out/"games.jsonl"
    done = list(map(json.loads,path.read_bytes().splitlines())) if path.exists() else []
    if len(done)>=N or [x["seed"] for x in done]!=list(range(FIRST,FIRST+len(done))):
        raise ValueError("completed or invalid prefix")
    with path.open("a",buffering=1) as stream, (out/"monitor.jsonl").open("a",buffering=1) as log:
        for i in range(len(done),N):
            permit(root)
            if i%16==0 or i==len(done):
                print(json.dumps(previous.monitor()),file=log)
            print(json.dumps(pair(FIRST+i),separators=(",",":")),file=stream)
            if (i+1)%64==0:
                print(i+1,flush=True)
        print(json.dumps(previous.monitor()),file=log)


if __name__=="__main__":
    cmd, root = sys.argv[1], Path(sys.argv[2])
    pilot.protect(root,320)
    if cmd=="freeze":
        previous.verify()
        with LOCK.open("x") as f:
            f.write(paired.dumps(protocol()))
        print("protocol",v7_lock.digest(LOCK),flush=True)
    verify()
    if cmd=="run":
        run(root)
