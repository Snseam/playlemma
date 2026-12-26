import json,sys
from pathlib import Path
from challenge.stats import verify,stats
from collections import Counter
from hashlib import sha256
D=Path(__file__).resolve().parent
def evaluate(files,start,n):
    rows=[json.loads(l) for f in files for l in f.open()]
    assert len(rows)==n
    pairs=[r['games'] for r in rows]
    assert all([g['seed'] for g in p]==[start+j]*2 and [g['seat'] for g in p]==[0,1] for j,p in enumerate(pairs))
    checked=verify(pairs)
    result=stats(pairs,draws=20000,seed=802346)
    result['replay']=checked
    result['cpu_ms_per_decision']=[sum(r['cpu'][i] for r in rows)/sum(r['calls'][i] for r in rows)/1e6 for i in (0,1)]
    result['counts']=sum((Counter(r['counts']) for r in rows),Counter())
    result['seed']=start
    result['games_sha256']=sha256(b''.join(f.read_bytes() for f in files)).hexdigest()
    return result
if __name__=='__main__':
    plan=json.load((D/'local-plan.json').open())
    x=evaluate([D/'local.jsonl'],plan['seed'],plan['deals'])
    (D/'local-summary.json').write_text(json.dumps(x,indent=2)+'\n')
    print(x['win_rate'],x['net'],x['sign'],x['cpu_ms_per_decision'])
