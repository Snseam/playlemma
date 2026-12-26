"""Single-view deployment. Our action selector imports no opponent weights."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
from .features import encode
from gpu.sample_fast import sample_hands
from compact.nine import finish
from compact.nine import Continuation
from tempfile import TemporaryDirectory
from shutil import copyfile

ROOT=Path(__file__).resolve().parents[1]

def config(model,mode='time',worlds=24,top=3,tag='round1',**extra):
    c=dict(model=model,mode=mode)
    if model not in ('V9','K8','K8fast'):
        folder=ROOT/'v10_data'/tag/model
        report=json.loads((folder/'report.json').read_text())
        c.update(path=str((folder/'weights.npz').relative_to(ROOT)),sha256=report['selected']['sha256'])
        if mode=='time':c.update(worlds=worlds,top=top)
        c.update(extra)
    return c

def native_model(cfg):
    name=cfg['model'][0]
    if name=='T':
        from .teacher import Native
    else:
        from .native import Native
    path=ROOT/cfg['path']
    if sha256(path.read_bytes()).hexdigest()!=cfg['sha256']:raise ValueError('model changed')
    return Native(name,path)

def shortlist(v,scores,top,diversity,margin):
    ids=sorted(range(len(scores)),key=lambda j:-scores[j])
    if not diversity and not margin:return ids[:top]
    best=ids[0]
    if margin:ids=[i for i in ids if scores[i]>=scores[best]-margin]
    if not diversity:return ids[:top]
    # Deprioritize interchangeable wings mildly, keeping distinct attachments
    # when their score is materially higher than any other body.
    keep=[];seen=set()
    def family(i):
        a=v.actions[i]
        return a.kind,a.rank,len(a.cards)
    while len(keep)<top and ids:
        pos=max(range(len(ids)),key=lambda j:scores[ids[j]]-diversity*(family(ids[j]) in seen))
        pick=ids.pop(pos);keep.append(pick);seen.add(family(pick))
    return keep

def make(config):
    c=config
    name=c['model'];mode=c.get('mode','time')
    if mode not in ('time','pure','strict'):raise ValueError('unknown budget')
    if name in ('K8','K8fast'):
        if name=='K8fast':
            from compact.speed import optimized
            return optimized
        from challenge.match import native,pick
        if mode=='pure':
            def kpure(v):
                if len(v.actions)==1:return 0
                q=native(v,(),True)[0]
                return max(range(len(q)),key=q.__getitem__)
            return kpure
        return lambda v:pick(v,'K8')[0]
    if name=='V9':
        from compact.quick import decide
        from compact.standalone import SETTINGS,check_weights
        check_weights()
        kw=SETTINGS if mode=='time' else dict(worlds=8 if mode=='strict' else 0,top=5,cut=0.,extra=False)
        return lambda v:decide(v,**kw)
    net=native_model(c)
    budgets=dict(pure=0,strict=8,time=c.get('worlds',24))
    worlds=budgets[mode]
    strict=mode=='strict'
    top=5 if strict else c.get('top',3)
    diversity=0. if strict else c.get('diversity',.012)
    margin=0. if strict else c.get('margin',0.)
    prior=c.get('prior',6.)
    bonus=c.get('bonus',1.)
    blend=c.get('blend',0.)
    if worlds:
        # The native engine keeps a memo table by observation. Independent
        # images prevent cache reuse between timed contestants on the same view.
        with TemporaryDirectory(prefix='pp45-side-') as folder:
            local=copyfile(ROOT/'compact/cache/quick.so',Path(folder)/'side.so')
            roller=Continuation('small-5.bin',str(local.resolve()))
    def choose(v):
        if len(v.actions)==1:return 0
        if worlds:
            f=finish(v,not strict)
            if f is not None:return f
        raw=net(*encode(v))
        q=raw[:,0]
        if blend:q=(1-blend)*q+blend*(raw[:,2]+(3/21)*np.tanh(raw[:,1]*.5))
        if not worlds:return int(q.argmax())
        q=q.tolist()
        ids=shortlist(v,q,top,diversity,margin)
        if len(ids)==1:return ids[0]
        hands=sample_hands(v.hand,v.opp_n,v.history,v.seat,worlds)
        if not hands:return ids[0]
        sub=replace(v,actions=tuple(v.actions[i] for i in ids))
        values=roller.infer(sub,hands,len(ids))[1]
        def key(j):
            pts,signs=values[j]
            return (sum(pts)+bonus*sum(signs))/len(hands)+prior*q[ids[j]],q[ids[j]]
        return ids[max(range(len(ids)),key=key)]
    return choose
