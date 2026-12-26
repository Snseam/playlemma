"""Offline verification of paired phase-two runs and real Codex V2 replies."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
from pathlib import Path
import json

from pp45.arena import Player, save
from pp45.audit import _read, _require, _same, _unique, _validate_call
from pp45.engine import deal
from pp45.player import View
from .live import play as replay_live
from .matches import describe, finish, plan
from .strategy import choose
from .value import BASE, DATA

RUNS = ("iteration", "net-v2", "dev-v3", "dev-v4", "holdout-v4")
_MODES = {"net1": {"net1"}, "net2": {"net2"},
          "style0": {"style0"}, "style1": {"style1"},
          "v2max": {"v2max", "v2-no-samples"}}


def _modes(policy):
    if policy in _MODES:
        return _MODES[policy]
    if policy.startswith("v4"):
        return {"one", "late2", "late3", "network-fallback", "pass-search"}
    if policy in ("v3", "posterior", "v3fast", "v3uniform"):
        return {"one", "late2", "late3", "network-fallback", "weighted", "uniform"}
    raise ValueError("Unknown local policy " + policy)


def replay_record(record, seed, players, *, recompute=False, remote=None):
    """Check every transition, with optional independent strategy recomputation."""
    tag = f"seed {seed} {players}"
    _require(isinstance(record, dict) and set(record) == {
        "seed", "players", "winner", "scores", "left", "bombs", "steps"}, tag+" fields")
    _require(_same(record["seed"], seed) and record["players"] == list(players), tag+" schedule")
    steps = record["steps"]
    _require(isinstance(steps, list) and steps, tag+" missing moves")
    state = deal(seed)
    counts = Counter(games=1)
    calls = []
    for ply, step in enumerate(steps):
        _require(state.winner is None, tag+" actions after game ended")
        _require(isinstance(step, list) and len(step) in (2,3), tag+" malformed action")
        index, mode = step[:2]
        view = View.from_state(state)
        _require(type(index) is int and 0 <= index < len(view.actions), tag+" illegal choice")
        _require(isinstance(mode,str), tag+" invalid mode")
        actor = players[state.turn]
        if len(view.actions) == 1:
            _require(index == 0 and mode == "forced" and len(step)==2, tag+" forced move")
            counts.update(forced=1)
        elif actor == remote:
            _require(len(step)==3 and type(step[2]) is int and step[2]>=0,
                     tag+" missing Codex row")
            _require(len(mode)==64 and all(c in "0123456789abcdef" for c in mode),
                     tag+" invalid Codex response key")
            calls.append((mode,step[2],view,index,seed))
            counts.update(codex=1)
        else:
            _require(len(step)==2 and mode in _modes(actor), tag+" unexpected policy mode")
            counts.update(local=1)
            if recompute:
                _require(_same(list(choose(view,actor)), step),
                         f"{tag} policy mismatch at ply {ply+1}")
                counts.update(recomputed=1)
        state = state.play(view.actions[index])
    _require(state.winner is not None, tag+" unfinished game")
    expected = finish(state,*players,seed,steps)
    _require(_same(record,expected), tag+" outcome or score mismatch")
    counts.update(moves=len(steps))
    return counts, calls


def read_pairs(path):
    out=[]
    for line in path.read_text().splitlines():
        pair = json.loads(line,object_pairs_hook=_unique)
        _require(isinstance(pair,list) and len(pair)==2,"Incomplete journal pair")
        out.extend(pair)
    return out


def verify_local(root, *, sample_pairs=3):
    cfg = _read(root/"plan.json")
    _require(set(cfg)=={"players","seed","deals","sha256"},"Invalid paired plan")
    a,b = cfg["players"]
    _require(_same(cfg,plan(a,b,cfg["seed"],cfg["deals"])),"Source/model hash mismatch")
    records=read_pairs(root/"games.jsonl")
    n = cfg["deals"]
    _require(type(n) is int and n>0 and len(records)==2*n,"Paired sample count mismatch")
    _require(type(sample_pairs) is int and sample_pairs>=0,"Invalid sample count")
    sampled = ({cfg["seed"]+round(i*(n-1)/(sample_pairs-1)) for i in range(sample_pairs)}
               if sample_pairs>1 else {cfg["seed"]} if sample_pairs else set())
    counts=Counter(pairs=n)
    for i,r in enumerate(records):
        seed=cfg["seed"]+i//2
        players=(a,b) if i%2==0 else (b,a)
        result,_=replay_record(r,seed,players,recompute=seed in sampled)
        counts.update(result)
    report=describe(records,a,b)
    _require(_same(report,_read(root/"summary.json")),"Paired statistics mismatch")
    return dict(counts=counts, sampled_seeds=sorted(sampled),summary=report,
                plan_sha256=sha256((root/"plan.json").read_bytes()).hexdigest(),
                journal_sha256=sha256((root/"games.jsonl").read_bytes()).hexdigest())


def verify_live(root, *, sample_pairs=3, workers=1):
    cfg=_read(root/"plan.json")
    agent,remote=cfg["players"]
    model=Player.parse(remote)
    # Exercise the run's own reconstruction, including its batching schedule.
    with redirect_stdout(StringIO()):
        report=replay_live(root,agent,model,cfg["seed"],cfg["deals"],cfg["batch"],
                           workers,run=False,fast=True)
    records=_read(root/"games.json")
    n=cfg["deals"]
    sampled=({cfg["seed"]+round(i*(n-1)/(sample_pairs-1)) for i in range(sample_pairs)}
             if sample_pairs>1 else {cfg["seed"]} if sample_pairs else set())
    counts=Counter(pairs=n)
    events=defaultdict(dict)
    for i,r in enumerate(records):
        seed=cfg["seed"]+i//2
        players=(agent,remote) if i%2==0 else (remote,agent)
        result,calls=replay_record(r,seed,players,recompute=seed in sampled,remote=remote)
        counts.update(result)
        for key,row,view,choice,seed in calls:
            _require(row not in events[key],"A Codex row controls two decisions")
            events[key][row]=(view,choice,seed)
    threads=set()
    total_usage=Counter()
    digests=[]
    for key,rows in sorted(events.items()):
        _require(sorted(rows)==list(range(len(rows))),"Missing Codex batch row")
        ordered=[rows[i] for i in range(len(rows))]
        _require(len({r[2] for r in ordered})==len(ordered),"Both views of a deal in one batch")
        event=_read(root/"calls"/(key+".json"))
        # Regenerate all original V2 feature values, not merely visible headings.
        actions=_validate_call(event,key,model,[r[0] for r in ordered],fast=False)
        _require(actions==[r[1] for r in ordered],"Codex action differs from game")
        _require(event["thread"] not in threads,"Codex thread reused")
        threads.add(event["thread"])
        total_usage.update(event["usage"])
        digests.append(key+" "+sha256((root/"calls"/(key+".json")).read_bytes()).hexdigest())
    _require(set(events)=={f.stem for f in (root/"calls").glob("*.json")},"Unused Codex calls")
    counts.update(calls=len(events))
    return dict(counts=counts,summary=report,sampled_seeds=sorted(sampled),
                calls_sha256=sha256("\n".join(digests).encode()).hexdigest(),usage=total_usage,
                plan_sha256=sha256((root/"plan.json").read_bytes()).hexdigest(),
                journal_sha256=sha256((root/"games.json").read_bytes()).hexdigest())


def evaluation_check(root, results):
    cfg=_read(root/"evaluation-plan.json")
    for rel,expected in cfg["hashes"].items():
        p=Path(rel)
        _require(not p.is_absolute() and ".." not in p.parts,"Invalid frozen source path")
        _require(sha256((BASE/p).read_bytes()).hexdigest()==expected,"Frozen source changed "+rel)
    candidate=cfg["candidate"]
    primary=cfg["primary"]
    p=_read(root/"holdout-v4"/"plan.json")
    _require((p["players"],p["seed"],p["deals"])==
             ([candidate,primary["policy"]],primary["seed"],primary["pairs"]),
             "Primary evaluation differs from registration")
    live=cfg["codex"]
    p=_read(root/"live-sol"/"plan.json")
    _require((p["players"],p["seed"],p["deals"],p["batch"])==
             ([candidate,live["model"]],live["seed"],live["pairs"],live["batch"]),
             "Codex evaluation differs from registration")
    _require(cfg["objective"]=="net score per game","Unexpected objective")
    return dict(candidate=candidate,
                primary_positive_interval=results["holdout-v4"]["summary"]["ci95"][0]>0,
                codex_positive_interval=results["live-sol"]["summary"]["ci95"][0]>0,
                evaluation_plan_sha256=sha256((root/"evaluation-plan.json").read_bytes()).hexdigest())


def verify(*,sample_pairs=3):
    results={}
    used=set()
    totals=Counter()
    for name in (*RUNS,"live-sol"):
        root=DATA/name
        cfg=_read(root/"plan.json")
        seeds=set(range(cfg["seed"],cfg["seed"]+cfg["deals"]))
        _require(not used.intersection(seeds),"Evaluation reuses deal seeds")
        used.update(seeds)
        print("Verifying",name,flush=True)
        results[name]=(verify_live(root,sample_pairs=sample_pairs) if name=="live-sol"
                       else verify_local(root,sample_pairs=sample_pairs))
        totals.update(results[name]["counts"])
        print(name,dict(results[name]["counts"]),flush=True)
    return dict(runs=results,totals=totals,evaluation=evaluation_check(DATA,results),
                verifier_sha256=sha256(Path(__file__).read_bytes()).hexdigest())


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--samples",type=int,default=3,help="Complete deal pairs to recompute per run")
    ap.add_argument("--write",action="store_true")
    args=ap.parse_args()
    if args.samples<0:
        ap.error("--samples must be nonnegative")
    result=verify(sample_pairs=args.samples)
    path=DATA/"verified.json"
    if args.write:
        save(path,result)
    _require(_same(result,_read(path)),"Verification differs from archived report")
    print("All game evidence verified",dict(result["totals"]))
    print(result["evaluation"])


if __name__=="__main__":
    main()
