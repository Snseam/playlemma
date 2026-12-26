"""Exact integer outcomes and private-cache, fresh-view timing."""
import json,time,unittest
from pathlib import Path
from random import Random
from statistics import mean
from hashlib import sha256
import platform,subprocess
from pp45.engine import deal
from pp45.player import View
from gpu.sample_fast import sample_hands
from v11.fast11 import Fast as Old
from .accelerator import Fast,CACHE


def examples(start,n,whole=False):
    for seed in range(start,start+n):
        s=deal(seed);rng=Random(seed)
        while s.winner is None:
            v=View.from_state(s)
            yield seed,v
            if not whole:break
            s=s.play(rng.choice(v.actions))

class Parity(unittest.TestCase):
    def test_rollouts(self):
        a,b=Old(),Fast();count=0
        for seed,v in examples(705000001,40,True):
            ids=list(range(min(len(v.actions),6)))
            hh=sample_hands(v.hand,v.opp_n,v.history,v.seat,20)
            self.assertEqual(a.evaluate(v,ids,hh),b.evaluate(v,ids,hh))
            self.assertEqual(a.values(v),b.values(v))
            count+=len(ids)*len(hh)
        self.assertGreater(count,20000)
    def test_empty_duplicate_invalid(self):
        a,b=Old(),Fast();v=View.from_state(deal(705000101))
        hh=sample_hands(v.hand,v.opp_n,v.history,v.seat,9)
        for ids,h in [([3,1,3,0],hh),([],hh),([0,1],())]:self.assertEqual(a.evaluate(v,ids,h),b.evaluate(v,ids,h))
        for ids in [[True],[-1],[len(v.actions)]]:
            with self.assertRaises(ValueError):b.evaluate(v,ids,hh)

def benchmark():
    a,b=Old(),Fast();rows=[]
    for seed,v in examples(705030001,600):
        q=a.values(v)
        if q!=b.values(v):raise ValueError('Root score')
        ids=sorted(range(len(q)),key=lambda i:-q[i])[:5]
        hh=sample_hands(v.hand,v.opp_n,v.history,v.seat,48)
        funcs=[('old',a),('new',b)]
        if seed%2:funcs.reverse()
        item={'seed':seed};out=[]
        for k,f in funcs:
            t=time.thread_time_ns();out.append(f.evaluate(v,ids,hh));item[k]=(time.thread_time_ns()-t)/1e6
        if out[0]!=out[1]:raise ValueError(seed)
        rows.append(item)
    result={'seed_start':705030001,'deals':600,'worlds':48,'candidates':5,'clock':'thread_time_ns, interleaved, private caches, root scoring and sampling excluded','source_sha256':sha256(Path(__file__).with_name('accelerator.cpp').read_bytes()).hexdigest(),'platform':platform.platform(),'cpu_mean_ms':{k:mean(r[k] for r in rows) for k in ['old','new']},'rows':rows}
    result['speedup']=result['cpu_mean_ms']['old']/result['cpu_mean_ms']['new']
    (CACHE/'accel-benchmark.json').write_text(json.dumps(result,indent=2))
    print({k:v for k,v in result.items() if k!='rows'})
if __name__=='__main__':
    import sys
    if '--benchmark' in sys.argv:benchmark()
    else:unittest.main()
