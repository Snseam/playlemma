"""Portable referee and statistics check, with optional original-machine live verification."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from challenge.stats import _summary, DRAWS, BOOTSTRAP_SEED, verify
from pp45.arena import save

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'v11_data'
D=DATA/'confirmation'
LOCK='8e8f759e2a53ed230a384cd82911b1f3405f87bd56d926b6721fc64c644874b1'
def read(p):return json.loads(p.read_bytes())
def digest(p):return sha256(p.read_bytes()).hexdigest()
def require(ok,thing):
    if not ok:raise ValueError(thing)
def journal(path):
    with (path/'games.jsonl').open() as f:return [json.loads(line) for line in f]

def summary(pairs):
    return _summary(pairs,draws=DRAWS,seed=BOOTSTRAP_SEED)

def match(key):
    d=D/key
    cfg=read(D/'protocol.json');op,label=key.split('-')
    planned=read(d/'plan.json');saved=read(d/'summary.json')
    require(planned['first']==saved['first']==cfg['candidate'] and planned['second']==saved['second']==cfg['references'][op],key)
    require(planned['source_sha256']==cfg['source_sha256'] and planned['library_threads']==1,key)
    require(planned['seed']==cfg['batches'][label] and planned['deals']==cfg['deals_each'],key)
    require(digest(d/'plan.json')==saved['plan_sha256'] and digest(d/'games.jsonl')==saved['games_sha256'],key)
    require(saved==read(D/'confirmation.json')['matches'][key],key)
    pairs=journal(d)
    require(len(pairs)==planned['deals'] and all(p[0]['seed']==planned['seed']+i for i,p in enumerate(pairs)),key)
    audit=verify(pairs)
    require(audit==saved['replay'],key)
    result=summary(pairs)
    require(all(saved[k]==v for k,v in result.items()),key)
    return dict(**result,replay=audit,games_sha256=saved['games_sha256'])

def run(live):
    require(digest(D/'protocol.json')==LOCK,'Protocol changed')
    cfg=read(D/'protocol.json');result=read(D/'confirmation.json')
    require(result['protocol_sha256']==LOCK and cfg['candidate']==read(DATA/'selected/player.json'),'Candidate')
    require(digest(DATA/'selected/filter.npz')==cfg['candidate']['filter_sha'],'Filter')
    require(digest(D/'timing/timing.json')==result['timing_sha256'] and digest(D/'timing-corpus.json')==cfg['timing_corpus_sha256'],'Timing')
    timing=read(D/'timing/timing.json')
    require(timing['budget']==read(D/'budget.json')==result['budget'] and result['budget']['candidates']['V11']['eligible'],'Budget')
    require(timing['policies']==dict(V11=cfg['candidate'],**cfg['references']),'Policies')
    for name,sig in cfg['source_sha256'].items():
        if Path(name).suffix not in {'.so','.js','.dylib'}:require(digest(ROOT/name)==sig,name)
    keys=[op+'-'+batch for op in cfg['opponents'] for batch in cfg['batches']]
    require(set(keys)==set(result['matches']),'Match set')
    require(abs(cfg['batches']['A']-cfg['batches']['B'])>=cfg['deals_each'],'Batches overlap')
    with ProcessPoolExecutor(4) as pool:
        matches=dict(zip(keys,pool.map(match,keys),strict=True))
    passed=all(r['passed'] for r in matches.values())
    require(result['passed']==passed,'Verdict')
    pooled={op:summary(journal(D/(op+'-A'))+journal(D/(op+'-B'))) for op in cfg['opponents']}
    gp=DATA/'cuda'
    require(read(gp/'plan.json')['cfg']==cfg['candidate'],'CUDA config')
    require(digest(gp/'games.jsonl')==read(gp/'report.json')['sha256']==digest(DATA/'dev/cuda-parity-V9/games.jsonl'),'CUDA parity')
    audit=verify(journal(gp))
    require(audit==read(gp/'report.json')['audit'],'CUDA referee')
    checked={}
    if live:
        from . import confirm,arena
        confirm._verify_timing(D,confirm.protocol(D))
        for key in keys:
            plan=read(D/key/'plan.json')
            arena._init(plan['first'],plan['second'])
            sample=Random(186135).sample(journal(D/key),16)
            for pair in sample:require(arena._pair(pair[0]['seed'])==pair,key)
            checked[key]=verify(sample)
    return dict(passed=passed,protocol_sha256=LOCK,games=sum(r['games'] for r in matches.values()),
        actions=sum(r['replay']['actions'] for r in matches.values()),matches=matches,pooled=pooled,
        cuda_parity=audit,live_reselection=checked,live_timing_checked=live)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--live',action='store_true');g.add_argument('--replay-only',action='store_true')
    args=p.parse_args();r=run(args.live)
    if args.live:save(DATA/'verified.json',r)
    elif (DATA/'verified.json').exists():
        ref=read(DATA/'verified.json')
        require(all(r[k]==ref[k] for k in r if not k.startswith('live_')),'Archived check differs')
    print(r['passed'],r['games'],r['actions'],r['pooled'])
