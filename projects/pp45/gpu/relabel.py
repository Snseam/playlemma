"""Generate shared-world search labels at V9 self-play decisions using CUDA.

Outputs search.bin with compact.generate's 391-float groups, plus generate.json.
Existing V8/V9 data remain untouched. Resume uses the last committed whole batch.
"""
from __future__ import annotations
from argparse import ArgumentParser
import array
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache
from hashlib import sha256
import json
import multiprocessing as mp
from pathlib import Path
from random import Random
from statistics import fmean
from time import monotonic
from pp45.arena import save
from pp45.belief import sample_hands
from pp45.engine import deal
from pp45.player import View
from compact.generate import PREVIOUS,OUT as WEIGHTS,WIDTH
from compact.policy import network
from compact.standalone import choose
from .rollouts import ROOT,Rollouts,build

START=181000001


def digest(path):
    h=sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def prepare(job):
    """CPU worker. Real hidden cards are used only by the referee."""
    seed,cfg=job
    rng=Random(seed+950331)
    s=deal(seed);groups=[[],[],[]]
    while s.winner is None:
        v=View.from_state(s)
        if len(v.actions)==1:i=0
        else:
            i=choose(v)
            kind=0 if not v.history else 1 if v.target is None else 2
            # One selected decision per stratum, with position-balanced weights.
            weight=1.+.8*(len(v.hand)>=9)+.6*(v.actions[i].kind in ('plane','four','triple'))
            groups[kind].append((v,weight))
            if rng.random()<cfg['exploration']:
                q=network(cfg['root_file']).infer(v)[0]
                ids=sorted(range(len(q)),key=lambda j:-q[j])[:5]
                i=rng.choice(ids)
        s=s.play(v.actions[i])
    selected=[]
    for group,prob in zip(groups,(.55,.98,.92)):
        if group and rng.random()<prob:
            selected.append(rng.choices([v for v,_ in group],[w for _,w in group])[0])
    model=network(cfg['root_file']);out=[]
    for v in selected:
        q=model.infer(v)[0]
        order=sorted(range(len(q)),key=lambda i:-q[i])
        ids=order[:cfg['top']]
        if len(order)>cfg['top']:
            ids+=rng.sample(order[cfg['top']:],min(cfg['extra'],len(order)-cfg['top']))
        sampler=sample_hands
        if cfg.get('fast'):
            from .sample_fast import sample_hands as sampler
        hh=sampler(v.hand,v.opp_n,v.history,v.seat,cfg['worlds'])
        if not hh:continue
        sub=replace(v,actions=tuple(v.actions[i] for i in ids))
        _,_,features=model.infer(sub,(),len(ids),True)
        out.append((seed,v,tuple(ids),tuple(q[i] for i in ids),bytes(features),hh))
    return out


def labels(prepared,runner):
    """Each candidate in one information set uses exactly the same worlds."""
    batches=[(v,ids,hh) for _,v,ids,_,_,hh in prepared]
    all_rows=runner.evaluate(batches)
    for item,rows in zip(prepared,all_rows,strict=True):
        seed,v,ids,q,features,hh=item
        data=array.array('f');values=[]
        if len(features)!=len(ids)*384*4:raise ValueError('Feature dimensions')
        for j,i in enumerate(ids):
            points,signs=rows[i]
            if len(points)!=len(hh) or len(signs)!=len(hh):raise ValueError('Missing worlds')
            net,win=fmean(points),fmean(signs)
            values.append(net+3*win)
            data.extend([len(ids),q[j],net,win,len(v.hand),int(bool(v.history)),j])
            data.frombytes(features[j*1536:(j+1)*1536])
        if len(data)!=len(ids)*WIDTH:raise ValueError('Training width')
        if array.array('I',[1]).tobytes()!=b'\x01\0\0\0':data.byteswap()
        stats=Counter(groups=1,rows=len(ids),early=int(len(v.hand)>=9),lead=int(v.target is None),
            relead=int(bool(v.history) and v.target is None),late=int(len(v.hand)<=3),
            changed=int(max(values)>values[0]+.01),outside5=int(max(values)>max(values[:5])+.01),
            extra=int(max(values)>max(values[:min(len(values),runner_top(runner))])+.01),
            trajectories=len(ids)*len(hh))
        meta=dict(seed=seed,ply=len(v.history),actions=list(ids),worlds=len(hh),rows=len(ids),
                  own_cards=len(v.hand),opponent_cards=v.opp_n)
        yield data.tobytes(),stats,meta


def runner_top(runner):return getattr(runner,'candidate_top',8)


def source_hashes():
    base=ROOT.parent
    files=['gpu/relabel.py','gpu/rollouts.py','gpu/rollouts.cu','compact/standalone.py',
        'compact/quick.py','compact/nine.py','compact/policy.py','challenge/student.py',
        'challenge/encode.hpp','challenge/rules.hpp','compact/light.cpp',
        'pp45/engine.py','pp45/player.py','pp45/belief.py']
    return {p:digest(base/p) for p in files}


def run(output,*,deals=24000,start=START,worlds=128,top=8,extra=2,workers=6,
        batch_deals=64,train_fraction=.9,exploration=.14,root_file='v8-6.bin',
        rollout_weights=None,cpu=False,compile=False,resume=False,fast=False):
    output=Path(output)
    if deals<2 or min(worlds,top,workers,batch_deals)<1 or extra<0:raise ValueError('Invalid sizes')
    if not 0<train_fraction<1 or not 0<=exploration<=1:raise ValueError('Invalid fractions')
    split_deals=int(deals*train_fraction)
    if not 0<split_deals<deals:raise ValueError('Need whole deals on both sides of split')
    weights=Path(rollout_weights or WEIGHTS/'small-5.bin').resolve()
    cfg=dict(root_file=root_file,worlds=worlds,top=top,extra=extra,exploration=exploration)
    if fast:
        if cpu:raise ValueError('fast requires CUDA')
        cfg['fast']=True
    snaps={name:digest(PREVIOUS/name) for name in ('v6-4.bin','student-8.bin','student-5.bin')}
    snaps[root_file]=digest(WEIGHTS/root_file)
    plan=dict(start=start,deals=deals,split_deals=split_deals,config=cfg,
        rollout_sha256=digest(weights),snapshots=snaps,sources=source_hashes(),
        trajectory='Frozen V9 public-view self-play with 14% top-five exploration by default',
        labels='Frozen small network continuation at every candidate, all candidates share public-compatible worlds',
        backend='cpu-test' if cpu else 'cuda-sm75',width=WIDTH)
    if fast:
        plan['sources'].update({'gpu/'+f:digest(ROOT/f) for f in ('bulk.py','bulk.cu','sample_fast.py')})
    output.mkdir(parents=True,exist_ok=True)
    planfile=output/'plan.json';datafile=output/'search.bin';groupsfile=output/'groups.jsonl'
    checkpoint=output/'checkpoint.json';reportfile=output/'generate.json'
    if planfile.exists():
        if not resume:raise ValueError('Existing dataset, use --resume or another output')
        if json.loads(planfile.read_text())!=plan:raise ValueError('Frozen generation plan changed')
    else:
        if any(p.exists() for p in (datafile,groupsfile,checkpoint,reportfile)):raise ValueError('Unowned output data')
        save(planfile,plan)
    if reportfile.exists():
        report=json.loads(reportfile.read_text())
        if digest(datafile)!=report['sha256'] or digest(groupsfile)!=report['groups_sha256']:
            raise ValueError('Completed dataset digest mismatch')
        return report
    state=json.loads(checkpoint.read_text()) if checkpoint.exists() else dict(next=0,bytes=0,group_bytes=0,counts={},training=None,split_row=None)
    counts=Counter(state['counts']);training=state['training'];split_row=state['split_row']
    if not 0<=state['next']<=deals:raise ValueError('Invalid resume point')
    library=ROOT/'cache'/('rollouts-cpu.so' if cpu else 'rollouts.so')
    if fast:
        from . import bulk,sample_fast
        if compile:bulk.build();sample_fast.build()
    elif compile:library=build(cpu=cpu)
    began=monotonic()
    ctx=mp.get_context('spawn')
    executor=ProcessPoolExecutor(max_workers=workers,mp_context=ctx) if workers>1 else None
    runner=bulk.Bulk(weights=weights) if fast else Rollouts(weights,library)
    runner.candidate_top=top
    try:
        with datafile.open('a+b') as data,groupsfile.open('a+b') as provenance:
            if data.seek(0,2)<state['bytes'] or provenance.seek(0,2)<state['group_bytes']:
                raise ValueError('Resume checkpoint exceeds saved file')
            data.truncate(state['bytes']);data.seek(state['bytes'])
            provenance.truncate(state['group_bytes']);provenance.seek(state['group_bytes'])
            cursor=state['next']
            def prefetch(index):
                stop=min(index+batch_deals,deals,split_deals if index<split_deals else deals)
                jobs=[(start+i,cfg) for i in range(index,stop)]
                return stop,executor.map(prepare,jobs,chunksize=1) if executor else map(prepare,jobs)
            stop,queue=prefetch(cursor)
            while cursor<deals:
                prepared=list(queue)
                if fast and stop<deals:next_batch=prefetch(stop)
                flat=[group for deal_groups in prepared for group in deal_groups]
                for blob,stats,meta in labels(flat,runner):
                    data.write(blob);counts.update(stats)
                    meta['split']='train' if meta['seed']<start+split_deals else 'validation'
                    provenance.write((json.dumps(meta,separators=(',',':'))+'\n').encode())
                counts['deals']+=stop-cursor
                data.flush();provenance.flush()
                if stop==split_deals:
                    split_row=data.tell()//(4*WIDTH);training=dict(counts)
                state=dict(next=stop,bytes=data.tell(),group_bytes=provenance.tell(),counts=dict(counts),
                           training=training,split_row=split_row)
                save(checkpoint,state);cursor=stop
                if cursor<deals:stop,queue=next_batch if fast else prefetch(cursor)
                print(f'deals {cursor}/{deals} groups {counts["groups"]} rollouts {counts["trajectories"]} seconds {monotonic()-began:.1f}',flush=True)
    finally:
        if executor:executor.shutdown(wait=True,cancel_futures=True)
    if not training or not split_row or split_row>=counts['rows']:raise ValueError('Training or validation groups are empty')
    report=dict(start=start,deals=deals,split_deals=split_deals,training=training,all=dict(counts),
        split_row=split_row,rows=counts['rows'],width=WIDTH,worlds=worlds,sha256=digest(datafile),
        snapshots=snaps,groups_sha256=digest(groupsfile),plan_sha256=digest(planfile),
        backend=plan['backend'],rollout_weights_sha256=digest(weights),trajectory_policy='V9',
        candidate_top=top,candidate_extra=extra,elapsed_this_invocation=monotonic()-began,
        validation_start=start+split_deals,validation_deals=deals-split_deals)
    save(reportfile,report)
    return report


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,default=ROOT.parent/'gpu_data'/'relabel-v10')
    ap.add_argument('--start',type=int,default=START)
    ap.add_argument('--deals',type=int,default=24000)
    ap.add_argument('--worlds',type=int,default=128)
    ap.add_argument('--top',type=int,default=8)
    ap.add_argument('--extra',type=int,default=2)
    ap.add_argument('--workers',type=int,default=6)
    ap.add_argument('--batch-deals',type=int,default=64)
    ap.add_argument('--train-fraction',type=float,default=.9)
    ap.add_argument('--exploration',type=float,default=.14)
    ap.add_argument('--root-file',default='v8-6.bin')
    ap.add_argument('--rollout-weights',type=Path)
    ap.add_argument('--cpu-test',action='store_true')
    ap.add_argument('--build',action='store_true')
    ap.add_argument('--resume',action='store_true')
    ap.add_argument('--fast',action='store_true',help='Overlap CPU self-play with batched T4 labels')
    a=ap.parse_args()
    print(json.dumps(run(a.output,deals=a.deals,start=a.start,worlds=a.worlds,top=a.top,extra=a.extra,
        workers=a.workers,batch_deals=a.batch_deals,train_fraction=a.train_fraction,exploration=a.exploration,
        root_file=a.root_file,rollout_weights=a.rollout_weights,cpu=a.cpu_test,compile=a.build,resume=a.resume,fast=a.fast),indent=2),flush=True)


if __name__=='__main__':main()
