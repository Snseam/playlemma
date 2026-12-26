"""Actual Codex V2 vs local phase-two agent, paired. Replay never calls Codex."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import monotonic
import json
import subprocess
from pp45.arena import Game, Player, query, save
from pp45.audit import _validate_call, _read, _same, _require
from pp45.player import View
from .matches import describe, finish, plan, prepare, BASE
from .strategy import choose


def _policy(job):
    v,policy=job
    return choose(v,policy)


def _event(root,model,batch,expected,fast):
    game,idx=batch[0]
    key=expected[idx]["steps"][len(game.steps)][1]
    _require(isinstance(key,str) and len(key)==64 and all(c in "0123456789abcdef" for c in key),
             "Unknown response")
    record=_read(root/"calls"/(key+".json"))
    choices=_validate_call(record,key,model,[View.from_state(g.state) for g,_ in batch],fast)
    return choices,key


def _packs(todo,limit):
    packs=[]
    for g,i in todo:
        for pack in packs:
            if len(pack)<limit and all(x.seed!=g.seed for x,_ in pack):
                pack.append((g,i))
                break
        else:
            packs.append([(g,i)])
    return packs


def config(agent,model,seed,n,batch,cli):
    d=plan(agent,str(model),seed,n)
    d.update(batch=batch,cli=cli,model=model.model)
    d["sha256"]["phase2/live.py"]=sha256(Path(__file__).read_bytes()).hexdigest()
    return d


def play(root, agent, model, seed, n, batch_size, workers, run=False, fast=False):
    if run:
        prepare(root,config(agent,model,seed,n,batch_size,
                            subprocess.check_output(["codex","--version"],text=True).strip()))
        (root/"calls").mkdir(exist_ok=True)
    else:
        cfg=_read(root/"plan.json")
        _require(_same(cfg,config(agent,model,seed,n,batch_size,cfg["cli"])),"Live plan mismatch")
    records=[] if run else _read(root/"games.json")
    a,b=agent,str(model)
    games=[Game(k,seats) for k in range(seed,seed+n) for seats in ((a,b),(b,a))]
    wave=0
    start=monotonic()
    tags=set()
    with ProcessPoolExecutor(max_workers=workers) as cpu, ThreadPoolExecutor(max_workers=3) as api:
        while True:
            local,remote=[],[]
            for idx,g in enumerate(games):
                g.forced()
                if g.state.winner is not None:
                    continue
                if g.players[g.state.turn]==a:
                    if fast:
                        step=records[idx]["steps"][len(g.steps)]
                        g.advance(step[0],step[1])
                        local.append((g,None))
                    else:
                        local.append((g,cpu.submit(_policy,(View.from_state(g.state),agent))))
                else:
                    remote.append((g,idx))
            packs=_packs(remote,batch_size)
            if not local and not packs:
                break
            tasks=[]
            for pack in packs:
                _require(len({g.seed for g,_ in pack})==len(pack),"Mirrored boards in the same batch")
                if run:
                    tasks.append(api.submit(query,model,[g for g,_ in pack],root))
                else:
                    tasks.append(api.submit(_event,root,model,pack,records,fast))
            for g,f in local:
                if f is not None:
                    i,mode=f.result()
                    g.advance(i,mode)
            for task,pack in zip(tasks,packs,strict=True):
                moves,key=task.result()
                tags.add(key)
                for i,((g,_),choice) in enumerate(zip(pack,moves,strict=True)):
                    g.advance(choice,key,i)
            wave+=1
            print("wave",wave,"local",len(local),"remote",len(remote),
                  "elapsed",round(monotonic()-start,1),flush=True)
    expected=[]
    for game in games:
        steps=[[s["choice"],s["source"],s["row"]] if s["row"] is not None else
               [s["choice"],s["source"]] for s in game.steps]
        expected.append(finish(game.state,*game.players,game.seed,steps))
    _require(tags=={p.stem for p in (root/"calls").glob("*.json")},"Orphaned responses")
    data=describe(expected,a,b)
    data["calls"]=len(tags)
    data["codex_decisions"]=sum(data["modes"].pop(tag,0) for tag in tags)
    data["modes"]["Codex"]=data["codex_decisions"]
    events=[_read(root/"calls"/(tag+".json")) for tag in tags]
    _require(len(tags)==len({r["thread"] for r in events}),"Duplicate model thread")
    data["retries"]=sum(len(r["errors"]) for r in events)
    if run:
        save(root/"games.json",expected)
        save(root/"summary.json",data)
    else:
        _require(_same(records,expected),"Live game mismatch")
        _require(_same(data,_read(root/"summary.json")),"Live stats mismatch")
    print(data)
    return data


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("directory",type=Path)
    ap.add_argument("--run",action="store_true")
    ap.add_argument("--fast",action="store_true")
    ap.add_argument("--agent",default="v4")
    ap.add_argument("--model",default="sol/v2")
    ap.add_argument("--seed",type=int,default=660001)
    ap.add_argument("--deals",type=int,default=64)
    ap.add_argument("--batch",type=int,default=16)
    ap.add_argument("--workers",type=int,default=3)
    args=ap.parse_args()
    if args.run:
        if args.fast or min(args.deals,args.batch,args.workers)<1:
            ap.error("Invalid run options")
        play(args.directory,args.agent,Player.parse(args.model),args.seed,args.deals,
             args.batch,args.workers,True)
    else:
        cfg=_read(args.directory/"plan.json")
        play(args.directory,cfg["players"][0],Player.parse(cfg["players"][1]),
             cfg["seed"],cfg["deals"],cfg["batch"],args.workers,False,args.fast)


if __name__=="__main__":
    main()
