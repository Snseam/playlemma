"""Small-5 parity and interleaved single-thread timing on V11-only dev seeds."""
from dataclasses import replace
import json
from hashlib import sha256
from pathlib import Path
import platform
from random import Random
from statistics import fmean,median
import time
import unittest
from pp45.engine import deal
from pp45.player import View
from pp45.belief import sample_hands
from compact.quick import fast
from .fast11 import Fast,CACHE,build


def reference(view,ids,hands):
    sub=replace(view,actions=tuple(view.actions[i] for i in ids))
    rows=fast().infer(sub,hands,len(ids))[1]
    return [rows[i] for i in range(len(ids))]


def positions(start,n,whole=False):
    if not 650000001<=start or start+n>651000000:raise ValueError("Outside V11 development seed range")
    for seed in range(start,start+n):
        s=deal(seed)
        rng=Random(seed+771)
        while s.winner is None:
            yield seed,View.from_state(s)
            if not whole:break
            s=s.play(rng.choice(s.actions()))


class Fast11Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.new=Fast()

    def test_bitwise_root_values(self):
        count=0
        for _,v in positions(650000001,30,True):
            old=fast().infer(v)[0]
            self.assertEqual(self.new.values(v),old)
            count+=len(old)
        self.assertGreater(count,2500)

    def test_every_candidate_world_matches_quick(self):
        count=0
        for _,v in positions(650010001,25,True):
            ids=list(range(min(5,len(v.actions))))
            h=sample_hands(v.hand,v.opp_n,v.history,v.seat,12)
            actual=self.new.evaluate(v,ids,h)
            self.assertEqual(actual,reference(v,ids,h))
            count+=len(ids)*len(h)
        self.assertGreater(count,12000)

    def test_candidate_order_duplicates_and_empty_worlds(self):
        v=View.from_state(deal(650015001))
        ids=[3,1,3,0]
        hands=sample_hands(v.hand,v.opp_n,v.history,v.seat,9)
        self.assertEqual(self.new.evaluate(v,ids,hands),reference(v,ids,hands))
        self.assertEqual(self.new.evaluate(v,ids,()),[([],[]) for _ in ids])
        self.assertEqual(self.new.evaluate(v,[],hands),[])
        for bad in ([-1],[len(v.actions)],[True]):
            with self.assertRaises(ValueError):self.new.evaluate(v,bad,hands)


def benchmark(n=300,worlds=36,top=3,start=650030001,tag="benchmark"):
    new=Fast()
    prepared=[]
    for seed,v in positions(start,n):
        # Select all actions before warm-up. Neither timed rollout cache sees
        # any of the measured continuations during preparation.
        q=fast().infer(v)[0]
        ids=sorted(range(len(q)),key=lambda i:-q[i])[:top]
        hh=sample_hands(v.hand,v.opp_n,v.history,v.seat,worlds)
        prepared.append((seed,v,ids,hh))
    # Each measured view is new. Warm-up deals never occur in the measured set.
    for _,v in positions(650020001,30):
        q=new.values(v)
        ids=sorted(range(len(v.actions)),key=lambda i:-q[i])[:top]
        hh=sample_hands(v.hand,v.opp_n,v.history,v.seat,worlds)
        if new.evaluate(v,ids,hh)!=reference(v,ids,hh):raise AssertionError("Warm-up mismatch")
    rows=[]
    for seed,v,ids,hh in prepared:
        funcs=[("quick",lambda:reference(v,ids,hh)),("fast11",lambda:new.evaluate(v,ids,hh))]
        if (seed-start)%2:funcs.reverse()
        item=dict(seed=seed,actions=len(v.actions),ids=ids,worlds=len(hh),order=[k for k,_ in funcs])
        outputs=[]
        for name,fn in funcs:
            cpu=time.thread_time_ns();wall=time.perf_counter_ns()
            outputs.append(fn())
            item[name]=dict(cpu_ms=(time.thread_time_ns()-cpu)/1e6,wall_ms=(time.perf_counter_ns()-wall)/1e6)
        if outputs[0]!=outputs[1]:raise AssertionError((seed,"Mismatch"))
        rows.append(item)
    def summary(name,clock):
        x=sorted(r[name][clock] for r in rows)
        return dict(mean=fmean(x),p50=median(x),p95=x[min(len(x)-1,int(.95*len(x)))])
    files=[Path(__file__),Path(__file__).with_name("fast11.cpp"),Path(__file__).with_name("fast11.py"),
           Path(__file__).resolve().parents[1]/"compact/cache/quick.so",
           Path(__file__).resolve().parents[1]/"compact_data/small-5.bin",build()]
    data=dict(seed_start=start,deals=n,worlds=worlds,top=top,stage="opening",
              timed="preselected identical ids and hands, full Python rollout wrapper; input sampling outside both timers",
              warmup_start=650020001,warmup_deals=30,compiler="clang++ -O3 -ffp-contract=off, hidden native symbols",
              architecture=platform.machine(),files={str(p):sha256(p.read_bytes()).hexdigest() for p in files},
              parity="all per-candidate per-world points and signs exactly equal",rows=rows,
              summary={k:{clock:summary(k,clock) for clock in ("cpu_ms","wall_ms")} for k in ("quick","fast11")})
    data["cpu_speedup"]=data["summary"]["quick"]["cpu_ms"]["mean"]/data["summary"]["fast11"]["cpu_ms"]["mean"]
    path=CACHE/("fast11-"+tag+".json")
    path.write_text(json.dumps(data,indent=2)+"\n")
    print({k:v for k,v in data.items() if k!="rows"},flush=True)
    return data


if __name__=="__main__":
    import sys
    if "--benchmark" in sys.argv:benchmark()
    else:unittest.main()
