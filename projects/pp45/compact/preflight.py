"""Check both optimized players against their reference at calibration views."""
from .generate import ROOT,OUT
from .quick import fast
from .nine import fast as ref
from .speed import accelerated
from challenge import match
from pp45.belief import sample_hands
from pp45.arena import save
from compute.timing import decode,k8
from .speed import optimized
import json

def report():
    src=ROOT.parent/'compute_data'/'timing-corpus-calibration.json'
    data=json.loads(src.read_text())
    n=changed=rolls=diffs=0
    mx=km=0.
    kc=0
    for item in data['positions']:
        v=decode(item['view'])
        hh=sample_hands(v.hand,v.opp_n,v.history,v.seat,8)
        q,r,_=fast().infer(v,hh,5)
        p,t,_=ref().infer(v,hh,5)
        mx=max(mx,max(abs(a-b) for a,b in zip(q,p)))
        changed+=max(range(len(q)),key=q.__getitem__)!=max(range(len(p)),key=p.__getitem__)
        n+=len(q)
        rolls+=len(r)*len(hh)
        for i in r:
            if i not in t:diffs+=len(hh)
            else:diffs+=sum(a!=b for a,b in zip(zip(*r[i]),zip(*t[i])))
        a,b=match.native(v,hh,True)
        original=match.lib
        match.lib=accelerated()
        try:c,d=match.native(v,hh,True)
        finally:match.lib=original
        km=max(km,max(abs(x-y) for x,y in zip(a,c)))
        if b!=d or k8(v)!=optimized(v):kc+=1
    result=dict(positions=len(data['positions']),actions=n,small_network_max_abs=mx,small_top1_diff=changed,
        rollouts=rolls,small_rollout_diff=diffs,kuapao_max_abs=km,kuapao_trajectory_or_choice_diff=kc)
    print(result)
    if kc or km>1e-5 or mx>1e-5 or changed:raise AssertionError(result)
    return result

if __name__=="__main__":save(OUT/"preflight9.json",report())
