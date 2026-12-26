"""Equal weight per selected public history, then per seat."""
from statistics import mean
from hashlib import sha256
import json
from .run import HERE, SEEDS


def summarize():
    raw=(HERE/'results.json').read_bytes()
    data=json.loads(raw)
    rows=data['cases']
    if [r['seed'] for r in rows]!=SEEDS:
        raise ValueError('incomplete')
    out=dict(scope=data['scope'],protocol=data['protocol'],results_sha256=sha256(raw).hexdigest(),
             cases=len(rows),rank_pairs=sum(r['types'] for r in rows),
             physical=sum(r['physical'] for r in rows),infos=sum(sum(r['infos']) for r in rows))
    for key,unit,scale in [('net','points',1),('sign','win percentage points',50)]:
        exact=mean(r[key]['deep']['nashconv']*scale/2 for r in rows)
        curve={}
        for t in ('1','8','32','128','256'):
            gain=mean(sum(r[key]['trained'][t])*scale/2 for r in rows)
            gaps=[r[key]['equilibrium'][t]['nashconv']*scale/2 for r in rows]
            curve[t]=dict(trained_gain=gain, fraction_of_exact=gain/exact,
                          cfr_half_nashconv_mean=mean(gaps),cfr_half_nashconv_max=max(gaps))
        out[key]=dict(unit=unit,deep_half_nashconv_mean=exact,curve=curve)
    return out


if __name__=='__main__':
    print(json.dumps(summarize(),indent=2))
