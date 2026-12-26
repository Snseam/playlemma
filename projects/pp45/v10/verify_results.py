"""Verify released weights, pair journals, and independent re-timing using only Python 3.12+."""
import hashlib,json,sys
from pathlib import Path
from statistics import mean,median
from concurrent.futures import ProcessPoolExecutor
from challenge.stats import stats,verify
from pp45.arena import save
ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'v10_data';C=D/'confirmation'
def read(p):return json.loads(p.read_text())
def digest(file):return hashlib.sha256(file.read_bytes()).hexdigest()
def read_pairs(p):return [json.loads(x) for x in p.read_text().splitlines()]

def validate(file):
    if file.name=='games.jsonl':
        summary=read(file.parent/'summary.json');plan=read(file.parent/'plan.json')
        assert summary['games_sha256']==digest(file) and summary['plan_sha256']==digest(file.parent/'plan.json')
        assert plan['first']==summary['first'] and plan['second']==summary['second']
        if 'path' in plan['first']:assert digest(ROOT/plan['first']['path'])==plan['first']['sha256']
        pairs=read_pairs(file)
        assert len(pairs)==plan['deals']
        assert all(p[0]['seed']==plan['seed']+i for i,p in enumerate(pairs))
    else:
        summary=read(file.with_suffix('.json'))
        assert summary['records']==digest(file)
        pairs=read_pairs(file)
    replay=verify(pairs)
    assert replay['verified']
    if file.parent.parent in (C,D/'size') or file.parent==D/'cuda-dev':
        actual=stats(pairs)
        for key in ('deals','games','wins','total_net','win_rate','net'):
            if actual[key]!=summary[key]:raise ValueError((file,key))
    return dict(games=summary['games'],decisions=replay['model_or_policy_choices'],sha256=digest(file))

def main():
    assert sys.version_info>=(3,12)
    p=read(C/'protocol.json')
    assert digest(C/'protocol.json')=='df9d7a41bf2d9b072dd1690b8eaf56070724c5e38e83dcb55be80355b6527a09'
    assert digest(ROOT/'v10/confirm.py')==p['program']
    w={}
    for file in sorted(D.glob('round*/*/report.json')):
        r=read(file);assert r['epochs']==len(r['curve'])
        w[file.parent.name]=digest(file.with_name('weights.npz'))
        assert w[file.parent.name]==r['selected']['sha256']
    assert len(w)==17
    records=sorted([*D.glob('dev*/*/games.jsonl'),*C.glob('*/games.jsonl'),*(D/'size').glob('*/games.jsonl'),*(D/'cuda-dev').glob('*.jsonl')])
    assert len(records)==17*3*2+4+4+6+4
    with ProcessPoolExecutor(max_workers=6) as pool:checks={str(f.relative_to(D)):r for f,r in zip(records,pool.map(validate,records))}
    timing={}
    for name in ['L-deep','V9','K8fast','K8']:
        t=read(C/'recheck'/name/'timing.json')
        assert t['policies']=={name:p['timing'][name]}
        assert t['corpus_sha256']==digest(C/'timing/corpus.json')
        timing[name]=t['summary'][name]['nonforced']
        assert read(C/'recheck'/name/'audit.json')[name]['changed']==0
    budget={op:all(timing['L-deep'][k]['mean_ms']<=timing[op][k]['mean_ms'] for k in ('thread_cpu_ms','wall_ms')) for op in ('K8','K8fast','V9')}
    wins={}
    for op in p['opponents']:
        ranges=set();all_pairs=[];success=budget[op]
        for tag,start in p['batches'].items():
            folder=C/(op+'-'+tag)
            plan=read(folder/'plan.json')
            assert plan['seed']==start and plan['deals']==p['deals_each']
            assert plan['first']==p['timing'][p['model']] and plan['second']==p['timing'][op]
            assert plan['source_sha256']==p['source_sha256']
            seeds=set(range(start,start+plan['deals']))
            assert ranges.isdisjoint(seeds);ranges.update(seeds)
            result=read(folder/'summary.json')
            success &= result['win_rate']['ci95'][0]>.50 and result['net']['ci95'][0]>0
            all_pairs.extend(read_pairs(folder/'games.jsonl'))
        a=stats(all_pairs)
        wins[op]=dict(passed=success,**{k:a[k] for k in ('games','wins','deals','net','win_rate')})
    out=dict(total_verified_games=sum(r['games'] for r in checks.values()),journal_count=len(checks),sources=checks,
             formal=wins,weights=w,isolated_budget=budget,timing=timing)
    print(out['total_verified_games'],len(checks),wins,budget)
    if '--write' in sys.argv:save(D/'verified.json',out)
    elif out!=read(D/'verified.json'):raise ValueError('differs from saved verification')

if __name__=='__main__':main()
