"""Rebuild CSV, validate archived timing and provide an independent paired summary."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import fmean,stdev
from math import sqrt
import csv,json,io
from compute import timing as t
from pp45.arena import save
from pp45.engine import deal
from .generate import ROOT,OUT
from .lock9 import BATCHES,MAIN,lock,limits
from .final import BATCHES as V8

def read(p):return json.loads(p.read_text())

def clocks():
    data=read(t.OUT/'timing-v9-final.json')
    corpus=read(t.OUT/'timing-corpus-holdout9.json')
    t.validate(corpus)
    if sorted(r['index'] for r in data['rows'])!=list(range(1200)):raise ValueError("Missing timing rows")
    for row in data["rows"]:
        src=corpus['positions'][row['index']]
        if any(src[k]!=row[k] for k in ['seed','ply','stratum']):raise ValueError("Different state")
        if any(not 0<=z['action']<len(src['view']['actions']) for z in row['results'].values()):
            raise ValueError("Invalid action")
    for who,stats in data['summary'].items():
        for h in ['overall',*stats['strata']]:
            rows=data['rows'] if h=='overall' else [r for r in data['rows'] if '/'.join(r['stratum'])==h]
            if len(rows)!=(1200 if h=='overall' else 200):raise ValueError("Strata changed")
            for metric,m in (stats['overall'] if h=='overall' else stats['strata'][h]).items():
                if t.metric([r["results"][who][metric] for r in rows],20.)!=m:raise ValueError('Timing mismatch')
    return dict(positions=len(data['rows']),first=Counter(r['order'][0] for r in data['rows']),
                selected_actions_disagree=sum(r['results']['K8']['action']!=r['results']['K8fast']['action'] for r in data['rows']))


def report():
    lock()
    ratios,mismatch=limits()
    journal_hash=read(OUT/'confirmation9.json')['journals']
    samples={}
    for batch in MAIN:
        journal=OUT/batch/'games.jsonl'
        if sha256(journal.read_bytes()).hexdigest()!=journal_hash[batch]:raise ValueError('Digest mismatch')
        a,b=[],[]
        for j,line in enumerate(journal.read_text().splitlines()):
            seed=BATCHES[batch]['seed']+j
            g=json.loads(line)
            if [r['seat'] for r in g]!=[0,1] or any((r['seed'],r['first'])!=(seed,deal(seed).turn) for r in g):
                raise ValueError("Mismatched physical seat")
            a.append(sum(r['winner']==r['seat'] for r in g)*.5)
            b.append(sum(r['score'] for r in g)*.5)
        stats=read(OUT/batch/'summary.json')
        if len(a)!=BATCHES[batch]['n']:raise ValueError('Incomplete sample')
        metrics={}
        for k,x in [('win_rate',a),('net',b)]:
            mu=fmean(x);se=stdev(x)/sqrt(len(x))
            if mu!=stats[k]['mean'] or se!=stats[k]['se']:raise ValueError('Recalculation mismatch')
            metrics[k]=dict(mean=mu,se=se,normal_99=[mu-2.5758293*se,mu+2.5758293*se])
        samples[batch]=metrics
    output=io.StringIO(newline="")
    wr=csv.writer(output)
    wr.writerow(['批次','我方','对手','首种子','副数','局数','胜局','胜率','胜率95%下限','胜率95%上限','总净分','场均净分','净分95%下限','净分95%上限','剔除全关副净分','核验动作数'])
    games=actions=0
    for tag in (*V8,*BATCHES,'v9-sol'):
        cfg=read(OUT/tag/'plan.json')
        d=read(OUT/tag/('paired.json' if tag=='v9-sol' else 'summary.json'))
        who="V8" if tag in V8 else "V9"
        if tag in ('v9-strict','strict8'):who+=' 8×5'
        if tag in ('v9-pure','raw'):who+=' 纯网'
        name=cfg.get('opponent','Codex Sol V2')
        opponent={'V2':'V2-max','RF':'RunFast PP45','pure':'Kuapao 纯网'}.get(name,name)
        wr.writerow([tag,who,opponent,cfg['seed'],d['deals'],d['games'],d['wins'],d['win_rate']['mean'],
                    *d['win_rate']['ci95'],d['total_net'],d['net']['mean'],*d['net']['ci95'],
                    d['without_shutouts']['net']['mean'],d['replay']['actions']])
        if tag not in V8:
            if not d['replay']['verified']:raise ValueError("Unverified")
            games+=d['games'];actions+=d['replay']['actions']
    return dict(primary=samples,timing=clocks(),ratios=ratios,v9_all_including_secondary=dict(games=games,actions=actions)),output.getvalue()

if __name__=="__main__":
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('--write',action='store_true')
    a=ap.parse_args()
    d,s=report()
    js=OUT/'evidence9.json'
    csv_file=ROOT.parent/'phase2_reports'/'benchmarks.csv'
    if a.write:
        save(js,d);csv_file.write_bytes(s.encode('utf-8-sig'))
    if read(js)!=d or csv_file.read_bytes()!=s.encode('utf-8-sig'):raise ValueError("Archive changed")
    print(d["v9_all_including_secondary"])
