"""First divergence, stratified by phase. No policy changes."""
from .arena import *
from .trees import D,write
from pp45.engine import show
from pp45.player import label
def main():
    rows=[r for k in ['A','B'] for r in load(D/'formal'/(k+'.jsonl'))];assert len(rows)==2048
    out={};cases=[]
    for m in MODES:
        bins={}
        for row in rows:
            a,b=row['games'][m]
            if a['steps']==b['steps']:continue
            s=deal(row['seed'])
            for i,j in zip(a['steps'],b['steps']):
                if i!=j:break
                s=s.play(s.actions()[i])
            v=View.from_state(s);assert v.opp_n<=3
            key='small' if len(v.hand)<=3 else 'asymmetric'
            t=bins.setdefault(key,Counter());net=a['score']+b['score']
            w=(a['winner']==0)+(b['winner']==1)-1
            t.update(deals=1,net=net,extra=w,positive=int(net>0),negative=int(net<0))
            if m=='specialist':
                assert key=='small'
                new,old=(i,j) if s.turn==0 else (j,i)
                cases.append(dict(seed=row['seed'],own=show(v.hand),other=v.opp_n,target=label(v.target) if v.target else None,
                    new=label(v.actions[new]),old=label(v.actions[old]),won_delta=w,net=net))
        out[m]=bins
    print(out);write(D/'diagnosis.json',dict(bins=out,cases=cases))
if __name__=='__main__':main()
