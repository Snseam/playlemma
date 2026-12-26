"""Development set only. Standalone full games against each frozen version."""
from pathlib import Path
import json
def jobs(name,rows,start,deals=5000,opponents=('V9',)):
    d=Path('v11_data')
    r=json.loads((d/'filter2/report.json').read_text())
    common=dict(filter=str(d/'filter2/policy.npz'),filter_sha=r['selected']['sha256'])
    j=[]
    for key,pw,extras in rows:
        c=dict(common,power=pw,**extras)
        for op in opponents:
            j.append(dict(name=key,op=op,cfg=c,start=start,n=deals))
    file=d/(name+'.json')
    if file.exists():raise FileExistsError(file)
    file.write_text(json.dumps(j,indent=2)+'\n')
if __name__=='__main__':
    base=dict(worlds=48,top=3,bonus=1.8,prior=6,late=2,opening={'worlds':34,'prior':6,'bonus':1})
    jobs('third',[('extra2',.65,base),('low',.55,dict(base,worlds=34,bonus=1.1)),('focus',.7,dict(base,worlds=43,bonus=1.3,prior=4.))],656000001,7400)
