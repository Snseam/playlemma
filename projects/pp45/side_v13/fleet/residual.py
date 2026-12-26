"""Exact best response to the main frozen Specialist on the 16 reset ranges."""
import json,hashlib,statistics,time
from pathlib import Path
from side_v13.endgame import Game,prefix
from side_v13.run import HERE,SEEDS
from v13.compact import Specialist
from v13.evidence import digest
from v12.deep import HASH
D=HERE/'fleet'
def main():
    protocol=Path('v13_data/protocol.json')
    assert digest(protocol)=='2ed88376733cbf5ffc53be80d3246aa2195b4226fcb673f297dc511dc9e2d69c'
    plan=json.loads(protocol.read_text())
    assert plan['config']=={'specialist':True} and plan['baselines']['deep']==HASH
    for k,h in plan['files'].items():
        if k.startswith('v13'):assert digest(Path(k))==h
    base=json.loads((HERE/'results.json').read_text())
    policy=Specialist()
    out=dict(protocol=digest(protocol),baseline=digest(HERE/'results.json'),scope=base['scope'],cases=[])
    start=time.monotonic()
    for seed,b in zip(SEEDS,base['cases'],strict=True):
        assert seed==b['seed']
        g=Game(prefix(seed))
        assert g.weight==b['physical'] and g.count==b['types']
        x=[pl.policy(policy) for pl in g.players]
        row=dict(seed=seed,net=g.audit(x,0),sign=g.audit(x,1))
        for k in ('net','sign'):
            lo,hi=b[k]['equilibrium']['256']['bounds']
            a,z=row[k]['bounds']
            assert a<=hi+1e-10 and z>=lo-1e-10
        out['cases'].append(row)
        print(seed,round(time.monotonic()-start,1),flush=True)
    for k,scale in [('net',.5),('sign',25)]:
        out[k]={name:statistics.mean(v*scale for v in vals) for name,vals in [
            ('v12',[b[k]['deep']['nashconv'] for b in base['cases']]),
            ('v13',[b[k]['nashconv'] for b in out['cases']])]}
    out['units']=['points','win percentage points']
    (D/'residual.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out['net'],out['sign'])
if __name__=='__main__':main()
