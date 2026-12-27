"""Integrity, legal replay and range enumeration checks for V14."""
import json,gzip
from .inputs import BASE,D,sha,View,deal
from .player import exact
from v13.ending import worlds
from league13.arena import load
from challenge.stats import verify

def read(p):return json.loads(p.read_text())

def verify_all():
    for path,h in read(D/'forensics/cases.json')['sources'].items():assert sha(BASE/path)==h
    train=read(D/'learn/report.json')
    assert train['done'] and sha(BASE/'v14/train.py')==train['source']
    for r in train['runs']:assert sha(D/'learn'/r['name'])==r['sha']
    check=read(D/'scale/report.json')
    assert check['done'] and check['sha']==sha(D/'scale/dense.npy')
    assert len(set(r['sha'] for r in check['runs']))==1
    assert sha(D/'target.jsonl')==read(D/'fit.json')['source']
    total=0
    for tag in ('pilot','plus'):
        r=read(D/tag/'run.json')
        for f,n,h in r['parts']:assert sha(D/tag/f)==h
        total+=r['rollouts']
        p=D/'cache'/(tag+'.gz');p.parent.mkdir(exist_ok=True)
        if not p.exists():
            with gzip.GzipFile(p,'wb',mtime=0) as out:
                for a in sorted((D/'fleet').glob('cn?-'+tag+'/games.jsonl')):out.write(a.read_bytes())
        assert sha(p)==r['input']
    fleet=D/'fleet'
    close=read(fleet/'closeout.json')
    assert read(D/'cleanup.json')['verified_absent']
    assert sha(fleet/'manifest.json')==close['manifest_sha']
    for f,digest in close['files'].items():assert sha(fleet/f)==digest
    for node in close['remote'].values():assert node['absent'] and node['containers_absent']
    assert all(not c['connected'] and c['socket_absent'] for c in close['controls'].values())
    dev6=read(D/'dev6.json')['opponents']
    compiled=read(D/'packed-check.json')
    assert compiled['input']==sha(D/'heldtime.json') and compiled['source']==sha(BASE/'v14/packed.py')
    cfg=read(D/'clock6.json')['cfg']
    assert read(D/'heldtime.json')['cfg']==read(D/'packedtime.json')['cfg']==cfg
    seen=set();games=0;deals=0;checked=0;labels=[]
    totals={k:[0,0,0] for k in dev6}
    for path in sorted((D/'fleet').glob('*/verified.json')):
        batch=read(path);p=path.parent/'games.jsonl'
        assert batch['verified'] and sha(p)==batch['artifact_sha']
        cleanup=read(path.parent/'cleanup.json')
        assert cleanup['removed'] and cleanup['container_absent'] and cleanup['rechecked']
        if path.parent.name.endswith('-dev6'):
            assert batch['config']==cfg
            for name,h in read(path.parent/'preflight.json')['source'].items():
                if name.startswith(('v14/','v14_data/')):assert sha(BASE/name)==h
        seeds=set(range(batch['start'],batch['seed_end']+1))
        assert not seen.intersection(seeds);seen.update(seeds)
        if 'opponents' not in batch:continue
        rows=load(p,batch['start']);assert len(rows)==len(seeds)
        for mode in ('deep','specialist'):
            pair=[r['games'][mode] for r in rows]
            replay=verify(pair);assert replay['verified']
            s=batch['scores'][mode]
            assert sum(g['winner']==g['seat'] for gs in pair for g in gs)==s['win']['mean']*2*len(pair)
            assert sum(g['score'] for gs in pair for g in gs)==s['net']['mean']*2*len(pair)
            if path.parent.name.endswith('-dev6'):
                totals[mode][0]+=2*len(pair)
                totals[mode][1]+=sum(g['winner']==g['seat'] for gs in pair for g in gs)
                totals[mode][2]+=sum(g['score'] for gs in pair for g in gs)
            games+=2*len(pair)
        deals+=len(rows)
        labels.append(path.parent.name)
        for row in rows[:32]:
            s=deal(row['seed'])
            for i in row['games']['deep'][0]['steps']:
                v=View.from_state(s)
                if len(v.actions)>1 and v.opp_n in (2,3):
                    h,c=exact(v)
                    assert dict(zip(h,c))==dict(worlds(v))
                    checked+=1;break
                s=s.play(v.actions[i])
    assert checked>0 and games==close['development_games'] and deals==close['development_deals']
    for k,(n,w,score) in totals.items():
        assert n==dev6[k]['games'] and w/n==dev6[k]['win']['mean'] and score/n==dev6[k]['net']['mean']
    audit=dict(batches=labels,development_deals=deals,development_games=games,range_crosschecks=checked,
               training_rollouts=total,dense_audit=check['dense']['rollouts'],test_used=False)
    print(audit);(D/'verification.json').write_text(json.dumps(audit,indent=2))
if __name__=='__main__':verify_all()
