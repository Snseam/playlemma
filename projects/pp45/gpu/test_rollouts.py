"""Verify every CUDA trajectory against CPU and report end-to-end batch throughput.

Run python3 -B -m gpu.test_rollouts --build --report gpu_data/rollouts.json.
Use --cpu-test for the same portable rule implementation without a CUDA device.
The CPU comparison requires compact/cache/light.so. No new dependencies.
"""
from __future__ import annotations
from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter
from pp45.engine import State,deal,parse
from pp45.player import View
from pp45.belief import sample_hands
from compact.nine import Continuation
from .rollouts import ROOT,Rollouts,build


def corpus(count,worlds,top):
    """Mix visited phases, random actions and uncommon legal finishing moves."""
    model=Continuation('small-5.bin','light.so')
    batches=[];strata=Counter()
    for seed in range(172881001,172931001):
        s=deal(seed);rng=Random(seed+901)
        candidates=[]
        while s.winner is None:
            v=View.from_state(s)
            if len(v.actions)>1:candidates.append(v)
            s=s.play(rng.choice(v.actions))
        if not candidates:continue
        v=rng.choice(candidates)
        q=model.infer(v)[0]
        order=sorted(range(len(q)),key=lambda i:-q[i])
        ids=order[:top]
        if len(order)>top:ids[-1]=rng.choice(order[top:])
        hh=sample_hands(v.hand,v.opp_n,v.history,v.seat,worlds)
        if not hh:continue
        strata[('early' if len(v.hand)>=9 else 'middle' if len(v.hand)>=4 else 'late')+('/lead' if v.target is None else '/reply')]+=1
        batches.append((v,tuple(ids),hh))
        if len(batches)==count:break
    if len(batches)!=count:raise RuntimeError('Not enough test cases')
    # These reach three/four/plane finishing and bomb-banking branches.
    for own,other in [('3334445','66778899'),('333344','555566'),('66QQQQ','334455778899JJK'),('3456789TJQKA2','33445566778899')]:
        v=View.from_state(State((parse(own),parse(other))))
        hh=sample_hands(v.hand,v.opp_n,v.history,v.seat,worlds)
        if hh:batches.append((v,tuple(range(len(v.actions))),hh))
    return model,batches,strata


def reference(model,batches):
    rows=[]
    for v,ids,hh in batches:
        sub=replace(v,actions=tuple(v.actions[i] for i in ids))
        raw=model.infer(sub,hh,len(ids))[1]
        rows.append({i:(list(raw[j][0]),list(raw[j][1])) for j,i in enumerate(ids)})
    return rows


def run(*,count=96,worlds=32,top=5,repeat=3,cpu=False,compile=False):
    if min(count,worlds,top,repeat)<1:raise ValueError('All sizes must be positive')
    library=ROOT/'cache'/('rollouts-cpu.so' if cpu else 'rollouts.so')
    if compile:library=build(cpu=cpu)
    model,batches,strata=corpus(count,worlds,top)
    runner=Rollouts(library=library)
    # C ABI and wrapper validation before expensive throughput tests.
    v,ids,hh=batches[0]
    for bad in [(v,(ids[0],ids[0]),hh),(v,(-1,),hh),(v,ids,((3,),))]:
        try:runner.evaluate([bad])
        except ValueError:pass
        else:raise AssertionError('Invalid task was silently accepted')
    if runner.evaluate([])!=[]:raise AssertionError('Empty batch changed')
    if runner.evaluate([(v,ids,())])!=[{i:([],[]) for i in ids}]:raise AssertionError('Empty world handling')
    runner.evaluate(batches[:1]);reference(model,batches[:1])
    start=perf_counter();want=reference(model,batches);cpu_seconds=perf_counter()-start
    durations=[]
    for _ in range(repeat):
        start=perf_counter();got=runner.evaluate(batches);durations.append(perf_counter()-start)
        if want!=got:
            diffs=[]
            for j,(a,b) in enumerate(zip(want,got,strict=True)):
                for i in a:
                    for n,((p,s),(q,t)) in enumerate(zip(zip(*a[i]),zip(*b[i]),strict=True)):
                        if (p,s)!=(q,t):diffs.append(dict(group=j,action=i,world=n,cpu=[p,s],gpu=[q,t]))
            raise AssertionError(dict(mismatch_count=len(diffs),examples=diffs[:10]))
    n=sum(len(ids)*len(hh) for _,ids,hh in batches)
    seconds=median(durations)
    return dict(backend='cpu-emulation' if cpu else 'cuda-sm75',positions=len(batches),strata=dict(strata),
        trajectories=n,matched=n,reference_seconds=cpu_seconds,batch_seconds=durations,
        median_seconds=seconds,trajectories_per_second=n/seconds,speedup=cpu_seconds/seconds,
        comparison='Exact integer final scores and signs for every action and hypothetical hand.',
        scope='Includes Python validation, packing, allocation and CPU/GPU copies. Excludes corpus generation and model loading.',
        source_sha256={p.name:sha256(p.read_bytes()).hexdigest() for p in [ROOT/'rollouts.cu',ROOT/'rollouts.py',Path(__file__)]},
        weights_sha256=sha256(runner.weights.read_bytes()).hexdigest())


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('--build',action='store_true')
    ap.add_argument('--cpu-test',action='store_true')
    ap.add_argument('--views',type=int,default=96)
    ap.add_argument('--worlds',type=int,default=32)
    ap.add_argument('--top',type=int,default=5)
    ap.add_argument('--repeat',type=int,default=3)
    ap.add_argument('--report',type=Path)
    a=ap.parse_args()
    data=run(count=a.views,worlds=a.worlds,top=a.top,repeat=a.repeat,cpu=a.cpu_test,compile=a.build)
    if a.report:
        a.report.parent.mkdir(parents=True,exist_ok=True)
        a.report.write_text(json.dumps(data,indent=2)+'\n')
    print(json.dumps(data,indent=2))


if __name__=='__main__':main()
