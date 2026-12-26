"""Independent, exploratory comparison after primary configuration was locked."""
import os
for k in ('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import json,itertools
from .arena import run,_sources,ROOT
from .policy import config
from challenge.stats import compare
from pp45.arena import save
D=ROOT/'v10_data'
def main():
    root=D/'size';root.mkdir(exist_ok=True)
    settings={}
    for i in (2,3):settings.update(json.loads((D/f'devspec{i}.json').read_text()))
    plan=dict(arms={m:settings[m] for m in ('M-deep','L-deep','T-deep')},opponents=['K8','V9'],
              seed=645001001,deals=4096,source_sha256=_sources(),
              purpose='separate secondary size study using the previously fixed settings. No model replacement. Pairwise intervals nominal, exploratory.')
    f=root/'design.json'
    if f.exists() and json.loads(f.read_text())!=plan:raise ValueError('changed config')
    save(f,plan)
    for opp in plan['opponents']:
        results={}
        for n,a in plan['arms'].items():
            out=root/(n+'-'+opp)
            if not (out/'summary.json').is_file():run(out,a,config(opp),plan['seed'],plan['deals'],8)
            results[n]=[json.loads(x) for x in (out/'games.jsonl').read_text().splitlines()]
        save(root/(opp+'-contrasts.json'),{a+' minus '+b:compare(results[a],results[b]) for a,b in itertools.combinations(results,2)})
if __name__=='__main__':main()
