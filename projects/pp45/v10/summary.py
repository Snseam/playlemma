"""Recompute the timing windows and policy match table from actual artifacts."""
from pathlib import Path
import csv,json,statistics,datetime
from pp45.arena import save
D=Path('v10_data')
def read(p):return json.loads(p.read_text())
def main():
    data=list(csv.reader((D/'telemetry.csv').open()))
    scope={'full':('04:07:30','04:40:28'),'preparation':('04:07:30','04:12:30'),
        'fit101':('04:12:30','04:22:23'),'fit_parallel_window':('04:13:10','04:20:57'),
        'cuda_audit_window':('04:25:15','04:27:42')}
    windows={}
    for k,(start,end) in scope.items():
        r=[list(map(float,x[1:])) for x in data if start<=x[0][11:19]<end]
        u=[x[0] for x in r]
        windows[k]=dict(utc_start=start,utc_end_exclusive=end,samples=len(r),avg_utilization=statistics.mean(u),
             median_utilization=statistics.median(u),at_least_90=sum(v>=90 for v in u),zero=sum(v==0 for v in u),
             peak_mib=max(x[1] for x in r),mean_power_w=statistics.mean(x[2] for x in r))
    save(D/'windows.json',windows)
    with (D/'matchups.csv').open('w',encoding='utf-8-sig') as f:
        wr=csv.writer(f)
        wr.writerow(['stage','model','mode','opponent','seed','deals','games','wins','win_rate','win_lower','win_upper',
                     'mean_net','net_lower','net_upper','journal_sha256'])
        for folder in ['dev','dev-time','size','confirmation']:
            for file in sorted((D/folder).glob('*/summary.json')):
                r=read(file);plan=read(file.with_name('plan.json'))
                w=r['win_rate'];s=r['net']
                wr.writerow([folder,r['first']['model'],r['first']['mode'],r['second']['model'],plan['seed'],
                    r['deals'],r['games'],r['wins'],w['mean'],*w['ci95'],s['mean'],*s['ci95'],r['games_sha256']])
        for file in sorted((D/'cuda-dev').glob('*-vs-*.json')):
            r=read(file);w=r['win_rate'];s=r['net'];a,b=file.stem.split('-vs-')
            wr.writerow(['cuda-dev',a,'24x3',b,read(file.with_name('plan.json'))['seed'],r['deals'],r['games'],r['wins'],
                         w['mean'],*w['ci95'],s['mean'],*s['ci95'],r['records']])
    with (D/'models.csv').open('w',encoding='utf-8-sig') as f:
        wr=csv.writer(f);wr.writerow(['round','model','parameters','groups','epochs','selected_epoch','batch',
            'training_seconds','peak_allocated_bytes','top3','regret','weights_sha256'])
        for file in sorted(D.glob('round*/*/report.json')):
            r=read(file);s=r['selected']
            wr.writerow([file.parent.parent.name,file.parent.name,r['parameters'],r['groups'],r['epochs'],s['epoch'],
               r['batch'],r['training_seconds'],r['peak_allocated'],s['top3'],s['regret'],s['sha256']])
if __name__=='__main__':main()
