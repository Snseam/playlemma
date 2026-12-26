"""Check downloaded files and replay all league trajectories without a GPU."""
from pathlib import Path
from collections import Counter
import csv,json,statistics
from .contest import digest,require,ROOT,save,deal
D=ROOT/'v12_data'
def read(p):return json.loads(p.read_bytes())
def audit():
    files={}
    for p in sorted(D.glob('received-*.json')):
        for f,h in read(p)['files'].items():
            require(digest(ROOT/f)==h,f)
            files[f]=h
    totals=Counter();models=Counter();seeds=set()
    for r in range(4):
        d=D/'league'/f'r{r}';log=read(d/'report.json')
        counts=Counter()
        for k,row in enumerate((d/'records.jsonl').read_text().splitlines()):
            seed,seat,other,steps,winner,net=json.loads(row)
            require(seed==log['start']+k and seed not in seeds and other in log['league'],seed)
            seeds.add(seed);counts[other]+=1
            s=deal(seed)
            for i in steps:
                from pp45.player import View
                v=View.from_state(s)
                require(0<=i<len(v.actions),'illegal')
                s=s.play(v.actions[i])
            require((s.winner,s.scores[seat])==(winner,net),seed)
        require(dict(counts)==log['opponents'] and counts.total()==log['games']==4096,r)
        models.update(counts)
        totals.update({k:log[k] for k in ('train','valid','games','rollouts')})
        totals['selfplay']+=counts[log['actor']]
    for d in [*(D/'league').glob('r?'),D/'fit1',D/'fit2',D/'imit',D/'roller']:
        for e in read(d/'report.json')['curve']:
            if e['epoch']:require(digest(d/f"e{e['epoch']}.bin")==e['sha256'],d.name)
    for f,log,key in [('train','league/plan','source'),('finetune','fit1/report','code'),('finetune','fit2/report','code'),('imitation','imit/report','source'),('imit_loop','roller/report','source')]:
        require(digest(ROOT/'v12'/(f+'.py'))==read(D/(log+'.json'))[key],f)
    for name,h in zip(*[iter(read(D/'fit2/report.json')['input'])]*2):
        require(digest(ROOT/'fleet_v12_data'/(name+'.tar.zst'))==h,name)
    require(read(D/'imit/report.json')['input']==digest(D/'olddev.gz'),'development data')
    gpu=list(csv.reader((D/'league/telemetry.csv').open()))
    return dict(receipts=len(list(D.glob('received-*.json'))),files=len(files),models=dict(models),**totals,
        gpu_samples=len(gpu),gpu_mean=statistics.mean(float(a[1]) for a in gpu),peak_mib=max(int(a[2]) for a in gpu),
        passed=True)
if __name__=='__main__':
    r=audit();print(r);save(D/'training-audit.json',r)
