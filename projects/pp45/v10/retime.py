"""Audit the original frozen contestants on the original positions in fresh interpreters."""
import os,json,shutil,sys,subprocess
from pathlib import Path
for k in ('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from .measure import measure
from pp45.arena import save
base=Path('v10_data/confirmation')
def run(name):
    td=base/'timing'
    t=json.loads((td/'timing.json').read_text())
    cfg=t['policies']
    out=base/'recheck'/name
    out.mkdir(exist_ok=True,parents=True)
    if not (out/'timing.json').is_file():
        shutil.copyfile(td/'warmup.json',out/'warmup.json')
        subset=cfg if name=='mixed' else {name:cfg[name]}
        m=measure(subset,t['seed'],t['per_stratum'],out,corpus_path=td/'corpus.json',order_seed=28019)
    else:m=json.loads((out/'timing.json').read_text())
    a={row['index']:row for row in t['rows']}
    summary={}
    for k,v in m['summary'].items():
        changed=sum(a[row['index']]['results'][k]['action']!=row['results'][k]['action'] for row in m['rows'])
        summary[k]=dict(changed=changed,**v['nonforced'])
        print(name,k,changed,*[round(v['nonforced'][q]['mean_ms'],4) for q in ('thread_cpu_ms','wall_ms')],flush=True)
        if changed:raise ValueError('action changed')
    save(out/'audit.json',summary)

if __name__=='__main__':
    if len(sys.argv)>1:run(sys.argv[1])
    else:
        for k in ['mixed','L-deep','V9','K8fast','K8']:
            subprocess.run([sys.executable,'-B','-m','v10.retime',k],check=True)
