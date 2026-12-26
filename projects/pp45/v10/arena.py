"""Resumable, deal-paired policy contests with authoritative offline replay."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from importlib import import_module
import json
import os
from pathlib import Path
from time import monotonic

from pp45.arena import save
from pp45.engine import deal
from pp45.player import View
from challenge.stats import stats, verify

ROOT = Path(__file__).resolve().parents[1]
_PLAYERS = None


def _factory(config):
    return import_module("v10.policy").make(_canonical(config))


def _canonical(value):
    return json.loads(json.dumps(value,sort_keys=True,allow_nan=False))


def _sources():
    paths = [ROOT/"pp45"/name for name in ("engine.py","player.py","belief.py","oracle.py")]
    paths += [ROOT/"v10"/name for name in
              ("arena.py","policy.py","models.py","features.py","features.hpp","native.py","native.cpp","teacher.cpp","teacher.py","features.cpp")]
    paths += [ROOT/f for f in ('gpu/sample_fast.py','gpu/cache/sample_fast.so','challenge/match.py',
        'challenge/sim.cpp','challenge/cache/sim.so','challenge/cache/model.js','challenge/student.py',
        'compact/policy.py','compact/nine.py','compact/quick.py','compact/standalone.py','compact/cache/quick.so',
        'compact/cache/player.so','compact/cache/sim-fma.so','compact_data/v8-6.bin','compact_data/small-5.bin')]
    paths += sorted((ROOT/"v10"/"cache").glob("*.so"))
    paths += sorted((ROOT/"v10"/"cache").glob("*.dylib"))
    paths = [p for p in paths if p.is_file()]
    return {str(p.relative_to(ROOT)):sha256(p.read_bytes()).hexdigest() for p in paths}


def _init(first, second):
    global _PLAYERS
    _PLAYERS = (_factory(first),_factory(second))


def _pair(seed):
    if _PLAYERS is None:
        raise RuntimeError("Policies not initialized")
    rows = []
    for seat in (0,1):
        s = deal(seed)
        first = s.turn
        steps = []
        while s.winner is None:
            v = View.from_state(s)
            if len(v.actions)==1:
                choice = 0
            else:
                policy = _PLAYERS[0] if s.turn==seat else _PLAYERS[1]
                choice = policy(v)
                if type(choice) is not int or not 0<=choice<len(v.actions):
                    raise ValueError(f"Seed {seed}: policy returned illegal index {choice!r}")
            steps.append(choice)
            s = s.play(v.actions[choice])
        rows.append(dict(seed=seed,seat=seat,first=first,winner=s.winner,
                         score=s.scores[seat],left=list(map(len,s.hands)),
                         bombs=list(s.bombs),steps=steps))
    return rows


def _read_journal(path, start, deals, repair=False, replay_records=True):
    if not path.exists():
        return []
    content=path.read_bytes()
    chunks=content.splitlines(keepends=True)
    rows=[]
    keep=0
    for i, chunk in enumerate(chunks):
        try:
            pair=json.loads(chunk)
        except (ValueError,UnicodeDecodeError):
            if repair and i==len(chunks)-1 and not chunk.endswith(b"\n"):
                with path.open("r+b") as handle:
                    handle.truncate(keep)
                break
            raise ValueError(f"Corrupt journal line {i+1}") from None
        if (len(rows)>=deals or not isinstance(pair,list) or len(pair)!=2
                or any(not isinstance(g,dict) for g in pair)):
            raise ValueError("Journal has too many or malformed pairs")
        if any(g.get("seed")!=start+i for g in pair):
            raise ValueError(f"Journal schedule differs at pair {i}")
        if replay_records:
            verify([pair])
        rows.append(pair)
        keep += len(chunk)
    if repair and rows and path.exists() and not path.read_bytes().endswith(b"\n"):
        with path.open("ab") as handle:
            handle.write(b"\n")
    return rows


def _plan(first,second,seed,deals):
    if type(seed) is not int or type(deals) is not int or deals<1:
        raise ValueError("Integer seed and positive deals required")
    return dict(first=_canonical(first),second=_canonical(second),seed=seed,deals=deals,
                source_sha256=_sources(),schema="paired-integer-actions-v1")


def _freeze(out,plan):
    path=out/"plan.json"
    if path.exists():
        if json.loads(path.read_text())!=plan:
            raise ValueError("Frozen contest differs, use a new output directory")
    else:
        if (out/"games.jsonl").exists():
            raise ValueError("Journal exists without a frozen plan")
        save(path,plan)


def replay(out):
    """Verify a complete journal and recompute its deterministic summary."""
    out=Path(out)
    plan=json.loads((out/"plan.json").read_text())
    if plan!=_plan(plan["first"],plan["second"],plan["seed"],plan["deals"]):
        raise ValueError("Frozen policy/referee sources changed")
    pairs=_read_journal(out/"games.jsonl",plan["seed"],plan["deals"],replay_records=False)
    if len(pairs)!=plan["deals"]:
        raise ValueError("Contest incomplete")
    audit=verify(pairs)
    report=stats(pairs)
    report["replay"]=audit
    report["first"]=plan["first"]
    report["second"]=plan["second"]
    report["plan_sha256"]=sha256((out/"plan.json").read_bytes()).hexdigest()
    report["games_sha256"]=sha256((out/"games.jsonl").read_bytes()).hexdigest()
    return report


def run(out,first,second,seed,deals,workers=1):
    """Run first against second on the same deals twice, reversing policy seats.

    Complete pairs are written in seed order. A partial final JSON line from an
    interrupted write is discarded on resume; any other corruption is rejected.
    Worker count may change during resume and is not a strategy parameter.
    """
    if type(workers) is not int or workers<1:
        raise ValueError("workers must be positive")
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    # Load/compile once in the parent before freezing the inference binaries.
    _init(first,second)
    plan=_plan(first,second,seed,deals)
    _freeze(out,plan)
    journal=out/"games.jsonl"
    existing=_read_journal(journal,seed,deals,repair=True,replay_records=False)
    jobs=range(seed+len(existing),seed+deals)
    started=monotonic()
    def append(results):
        with journal.open("a",encoding="utf-8") as handle:
            for n,pair in enumerate(results,len(existing)+1):
                handle.write(json.dumps(pair,separators=(",",":"))+"\n")
                handle.flush()
                if n%25==0:
                    os.fsync(handle.fileno())
                if n%100==0:
                    print(out.name,n,deals,round(monotonic()-started,2),flush=True)
            os.fsync(handle.fileno())
    if existing and len(existing)==deals:
        pass
    elif workers==1:
        append(map(_pair,jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers,initializer=_init,
                                 initargs=(plan["first"],plan["second"])) as pool:
            append(pool.map(_pair,jobs,chunksize=1))
    if _sources()!=plan["source_sha256"]:
        raise ValueError("Source changed during contest")
    report=replay(out)
    save(out/"summary.json",report)
    return report
