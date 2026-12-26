"""Independent local validation of returned worker outputs; no remote access."""
from v13.evidence import read,write,ROOT,digest
from side_v13.league.matches import score
from side_v13.league.fit import loss
from .trees import D
import json,numpy as np,sys
S=ROOT/'side_v13/league'
def data(paths):
    rows=[json.loads(line) for p in paths for line in p.open()]
    for row in rows:
        seed=row['league-deep'][0]['seed']
        assert all([g['seat'] for g in pair]==[0,1] and all(g['seed']==seed for g in pair) for pair in row.values())
    return rows
def validate(adapt=False):
    node=S/'cn2/results';r=read(node/'verified.json');d=read(node/'digests.json')
    assert len(d)==515 and r['verified'] and read(node/'cleanup.json')['container_absent'] and read(node/'cleanup.json')['removed']
    for f,h in d.items():assert digest(node/f)==h
    assert r['archive']==digest(S/'cn2/result.tar.zst')
    cn=data(sorted((node/'out').glob('*.jsonl')))
    assert len(cn)==1024 and [i['league-deep'][0]['seed'] for i in cn]==list(range(757070001,757071025))
    assert score(cn)==r['scores']
    both=data([S/'games.jsonl'])+cn
    before=score(both)
    assert len(both)==1792
    revised=data([S/'tuned-games.jsonl'])
    assert all(r['league-'+k]==b['league-'+k] for r,b in zip(revised,both,strict=True) for k in ('deep','specialist'))
    obj=read(S/'tuned-scores.json')
    assert obj['weights_sha']==digest(S/'robust.json') and obj['data_sha']==digest(S/'tuned-games.jsonl')
    assert score(revised)==obj['scores']
    t=read(S/'robust.json');reference=read(S/'fixed.json')['weights']; train=set()
    for k,h in t['datasets'].items():
        f=S/(k+'.npz');assert digest(f)==h
        with np.load(f,allow_pickle=False) as z:train.update(z['seed'].tolist())
    test=set(a['league-deep'][0]['seed'] for a in both)
    assert not test&train and len(test)==1792
    out=dict(files=len(d),node_archive=r['archive'],cn2_games=len(cn)*8,development_games=len(both)*8,
             combined=before,refit=obj['scores'],nll={},node_receipt=read(node/'cleanup.json'))
    for name,style in [('deep',0),('V12strict',4)]:
        z=np.load(S/('eval%d.npz'%style))
        rows=z['x'];seeds=z['seed'];assert np.all(z['style']==style)
        assert not set(seeds)&(train|test)
        diff=loss(rows@np.array(t['weights']))-loss(rows@np.array(reference))
        expected=read(S/'evaluation.json')[name]['vs_fixed']
        assert abs(float(diff.mean())-expected['delta'])<1e-10
        out['nll'][name]=expected
    if adapt:
        plan=read(S/'adaptive-plan.json')
        assert all(digest(ROOT/f)==h for f,h in plan['sha'].items())
        rows=data([S/'adaptive.jsonl']);assert len(rows)==plan['n']==1024
        seq=[r['league-deep'][0]['seed'] for r in rows]
        assert seq==list(range(plan['start'],plan['start']+1024)) and not set(seq)&(test|train)
        result=score(rows);assert result==read(S/'adaptive-scores.json')
        out.update(adaptive=result,adaptive_hash=digest(S/'adaptive.jsonl'))
    write(D/('supplement.json' if adapt else 'node-audit.json'),out)
    print('cn2 files',len(d),'games',len(cn)*8,'combined',before['change-deep'],'fresh',adapt)
if __name__=='__main__':validate('fresh' in sys.argv)
