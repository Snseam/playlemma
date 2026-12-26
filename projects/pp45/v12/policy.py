"""Frozen public-view opponents and league candidates. No hidden-state or deal inputs."""
from collections import Counter
from pathlib import Path
import json
from .accelerator import Fast
from . import reverse
from pp45.player import View
from compact.nine import finish
from gpu.sample_fast import sample_hands
from v11.policy import Root,shortlist,ROOT,WEIGHTS
from v11.fast11 import Fast as Old
from v11.filter import Posterior
from v11 import ending,posterior
from compact.policy import Player
from hashlib import sha256

def make(c):
    mode=c['mode'];model=c['model']
    if mode not in ('pure','strict','time') or model not in ('K48','V11','V12'):raise ValueError(c)
    counts=Counter(rollouts=0,searches=0)
    pure=mode=='pure';strict=mode=='strict';old=model=='V11'
    if model=='K48':
        from challenge.match import native,pick
        def choose(v):
            if not isinstance(v,View):raise ValueError('View')
            if len(v.actions)==1:return 0
            if pure:
                q=native(v,(),True)[0];return max(range(len(q)),key=q.__getitem__)
            i,meta=pick(v,'K48')
            if meta.get('n'):
                counts['searches']+=1
                counts['rollouts']+=min(len(v.actions),5)*meta['n']
            return i
        choose.counts=counts
        return choose
    cfg=json.loads((ROOT/'v11_data/selected/player.json').read_text())
    base=ROOT/'compact_data/v8-6.bin'
    if old:root=Root(base,WEIGHTS[base.name])
    else:
        p=ROOT/c['root']
        if sha256(p.read_bytes()).hexdigest()!=c['sha256']:raise ValueError('root checksum')
        player=Player(p);reference=Player(base)
        def root(v):
            blend=c.get('blend',1.) if mode!='time' or v.opp_n<=c.get('threshold',14) else c.get('opening_blend',0.)
            if blend==0:return reference.infer(v,(),0)[0]
            q=player.infer(v,(),0)[0]
            if blend==1:return q
            return [b+blend*(a-b) for a,b in zip(q,reference.infer(v,(),0)[0])]
    roller=Old() if old else Fast()
    if not pure:
        post=Posterior(ROOT/cfg['filter'],cfg['filter_sha'])
        if not strict:ending.build()
    def choose(v):
        if not isinstance(v,View) or not v.actions:raise ValueError('View')
        if len(v.actions)==1:return 0
        if not pure:
            f=finish(v,not strict)
            if f is not None:return f
            if not strict and v.opp_n==1:
                f=ending.choose(v,3.)
                if f is not None:
                    counts['exact']+=1;return f
        q=root(v)
        if pure:return max(range(len(q)),key=q.__getitem__)
        if strict:
            n,top,cut=48,5,0
            power,prior,bonus=(0.,6.,1.8) if old else (c.get('power',.78),c.get('prior',4.),c.get('bonus',2.5))
        elif v.opp_n<=6:
            n,top,cut,power,prior,bonus=110,6,.21,.9,2.5,2.
            if not old:n=c.get('late_n',110)
        else:
            n,top,cut,power,prior,bonus=34,3,.21,0.,6.,1.
            if not old and v.opp_n<15:
                n=c.get('worlds',34);power=c.get('power',.75)
                prior=c.get('prior',6.);bonus=c.get('bonus',1.);top=c.get('top',3)
        if not old:
            phase='open' if not v.history else 'late' if v.opp_n<=6 else 'follow' if v.target else 'renew'
            z=c.get('alt',{}).get(phase,{})
            if not strict:n,top,cut=z.get('n',n),z.get('top',top),z.get('cut',cut)
            power,prior,bonus=z.get('power',power),z.get('prior',prior),z.get('bonus',bonus)
        ids=shortlist(v,q,top,cut,0)
        if len(ids)==1:return ids[0]
        hh=sample_hands(v.hand,v.opp_n,v.history,v.seat,n)
        if not hh:return ids[0]
        weights=None
        if power and v.history and 1<v.opp_n<15:
            weights=post.weights(v,hh,power,.12)
        if not old and c.get('likelihood') and 1<v.opp_n<=c['likelihood'].get('limit',14):
            weights=reverse.reweight(v,hh,weights,c['likelihood'])
        rows=roller.evaluate(v,ids,hh)
        counts['searches']+=1;counts['rollouts']+=len(hh)*len(ids)
        if weights is None:values=[sum(a)+bonus*sum(b) for a,b in rows]
        else:values=[sum(z*(x+bonus*y) for x,y,z in zip(a,b,weights)) for a,b in rows]
        return ids[max(range(len(ids)),key=lambda j:(values[j]/len(hh)+prior*q[ids[j]],q[ids[j]]))]
    def clear():
        for fn in (reverse.history,ending._history,posterior._history,posterior._pack,posterior._convert):
            if hasattr(fn,'cache_clear'):fn.cache_clear()
    choose.clear_caches=clear
    choose.counts=counts
    return choose
