"""V11 paired contests, resumable journals and explicit macOS spawn workers."""
from __future__ import annotations

import os
for _key in ("OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[_key]="1"

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from importlib import import_module
import json
import multiprocessing
from pathlib import Path
from time import monotonic

from pp45.arena import save
from pp45.engine import deal
from pp45.player import View
from challenge.stats import stats, verify
from v10.arena import ROOT, _canonical, _read_journal, _freeze
from v10.arena import _sources as _old_sources
from v10.measure import assert_private_caches

_PLAYERS=None


def _factory(config):
    return import_module("v11.policy").make(_canonical(config))


def _sources():
    files={ROOT/path for path in _old_sources()}
    files.update(ROOT/"v11"/name for name in (
        "arena.py","measure.py","policy.py","features.py","features.hpp","native.py","native.cpp",
        "models.py","model.py","model.cpp","infer.py","infer.cpp",
        "fast11.py","fast11.cpp","belief.py","belief.cpp","ending.py","ending.cpp",
        "posterior.py","posterior.cpp","filter.py","filter.cpp"))
    files.update(ROOT/path for path in ("challenge/stats.py","challenge/student.cpp","challenge/encode.hpp","challenge/rules.hpp","compact/fast.cpp","compact/speed.py","v10/arena.py","v10/measure.py","compute/timing.py","pp45/arena.py"))
    from . import fast11,posterior
    files.update((fast11.build(),posterior.build()))
    files.update(ROOT/'v11/cache'/name for name in ('root11.so','belief.so','ending.so'))
    files.update((ROOT/"v11"/"cache").glob("*.dylib"))
    files.update((ROOT/"v11_data"/"selected").glob("*"))
    return {str(p.relative_to(ROOT)):sha256(p.read_bytes()).hexdigest()
            for p in sorted(files) if p.is_file()}


def _init(first,second):
    global _PLAYERS
    anchor=None
    if any(c.get("model")=="V9" for c in (first,second)):
        # Darwin can alias temporary copies by Mach-O install name.
        from compact.quick import fast
        anchor=fast()
    _PLAYERS=(_factory(first),_factory(second))
    assert_private_caches({"first":_PLAYERS[0],"second":_PLAYERS[1]},anchor)


def _pair(seed):
    if _PLAYERS is None:
        raise RuntimeError("Policies not initialized")
    pair=[]
    for seat in (0,1):
        s=deal(seed)
        first=s.turn
        steps=[]
        while s.winner is None:
            v=View.from_state(s)
            choice=0 if len(v.actions)==1 else _PLAYERS[s.turn!=seat](v)
            if type(choice) is not int or not 0<=choice<len(v.actions):
                raise ValueError(f"Seed {seed}: illegal policy action {choice!r}")
            steps.append(choice)
            s=s.play(v.actions[choice])
        pair.append(dict(seed=seed,seat=seat,first=first,winner=s.winner,score=s.scores[seat],
                         left=list(map(len,s.hands)),bombs=list(s.bombs),steps=steps))
    return pair


def _plan(first,second,seed,deals):
    if type(seed) is not int or type(deals) is not int or deals<1:
        raise ValueError("Integer seed and positive deal count required")
    return dict(first=_canonical(first),second=_canonical(second),seed=seed,deals=deals,
                source_sha256=_sources(),schema="v11-paired-integer-actions-v1",
                multiprocessing_start_method="spawn",library_threads=1)


def replay(out):
    out=Path(out)
    plan=json.loads((out/"plan.json").read_text())
    if plan!=_plan(plan["first"],plan["second"],plan["seed"],plan["deals"]):
        raise ValueError("Frozen V11 inference sources or configuration changed")
    pairs=_read_journal(out/"games.jsonl",plan["seed"],plan["deals"],replay_records=False)
    if len(pairs)!=plan["deals"]:
        raise ValueError("Contest incomplete")
    audit=verify(pairs)
    result=stats(pairs)
    result.update(first=plan["first"],second=plan["second"],replay=audit,
                  plan_sha256=sha256((out/"plan.json").read_bytes()).hexdigest(),
                  games_sha256=sha256((out/"games.jsonl").read_bytes()).hexdigest())
    return result


def run(out,first,second,seed,deals,workers=1):
    """Run identical deals twice with reversed policy seats, or resume their journal."""
    if type(workers) is not int or workers<1:
        raise ValueError("Positive worker count required")
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    _init(first,second)  # Compile/load in the parent before freezing native binaries.
    plan=_plan(first,second,seed,deals)
    _freeze(out,plan)
    journal=out/"games.jsonl"
    done=len(_read_journal(journal,seed,deals,repair=True,replay_records=False))
    started=monotonic()
    def append(results):
        with journal.open("a",encoding="utf-8") as handle:
            for n,pair in enumerate(results,done+1):
                handle.write(json.dumps(pair,separators=(",",":"))+"\n")
                handle.flush()
                if n%25==0:os.fsync(handle.fileno())
                if n%100==0:print(out.name,n,deals,round(monotonic()-started,2),flush=True)
            os.fsync(handle.fileno())
    jobs=range(seed+done,seed+deals)
    if done<deals:
        if workers==1:
            append(map(_pair,jobs))
        else:
            with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context("spawn"),
                                     initializer=_init,initargs=(plan["first"],plan["second"])) as pool:
                append(pool.map(_pair,jobs,chunksize=1))
    if _sources()!=plan["source_sha256"]:
        raise ValueError("Frozen source changed during contest")
    result=replay(out)
    save(out/"summary.json",result)
    return result


play=run


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--first",help="JSON config")
    parser.add_argument("--second",help="JSON config")
    parser.add_argument("--seed",type=int)
    parser.add_argument("--deals",type=int)
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--replay",action="store_true")
    args=parser.parse_args()
    if args.replay:
        result=replay(args.out)
    else:
        if any(v is None for v in (args.first,args.second,args.seed,args.deals)):
            parser.error("Supply --first --second --seed --deals, or use --replay")
        result=run(args.out,json.loads(args.first),json.loads(args.second),args.seed,args.deals,args.workers)
    print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
