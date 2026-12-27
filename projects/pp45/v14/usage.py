import csv,json
from datetime import datetime
from .inputs import np,sha,D
def load(name):
    with (D/'usage'/name).open() as f:rows=list(csv.reader(f))
    return [(datetime.strptime(a,'%Y/%m/%d %H:%M:%S.%f').timestamp(),float(b),float(c),float(d)) for a,b,c,d in rows]
def stats(rows):
    t,u,m,p=np.array(rows).T
    return dict(sample_count=len(rows),seconds=round(t[-1]-t[0],3),mean_busy=float(u.mean()),zero_pct=float((u==0).mean()*100),max_mib=int(m.max()),mean_watt=float(p.mean()),peak_watt=float(p.max()))
if __name__=='__main__':
    a=load('first.csv');b=load('second.csv')
    rows={r[0]:r for r in a+b}
    run=json.loads((D/'plus/run.json').read_text())
    part=[r for r in b if r[0]-b[0][0]<=run['seconds']]
    usage=dict(first=stats(a),second=stats(b),labels=stats(part),train_resident=stats([r for r in a if r[2]>=2000]),
               start_to_last_label=stats([rows[k] for k in sorted(rows) if k<=part[-1][0]]),
               source={f.name:sha(f) for f in (D/'usage').iterdir() if f.is_file()})
    print(usage)
    (D/'usage.json').write_text(json.dumps(usage,indent=2))
