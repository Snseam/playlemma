"""Secondary confirmation for the complete original K48 decision time only."""
from . import dev,search,match
from .audit import read,D,ROOT,require,save,digest
from .verify import corrected,same_play
import random,sys
out=D/'paired-k48'
def register():
    c=read(D/'sized-dev.json')['specs']['sized'][0]
    c.update(roller=c.pop('rollfile'),roller_sha=c.pop('rollsha'))
    files=read(D/'formal-time/protocol.json')['spec']['files']
    files['v12/paired_time.py']=digest(__file__)
    matches=[dict(name='K48-'+batch,batch=batch,first=c,second=dict(model='K48',mode='time'),seed=seed,deals=3072) for batch,seed in zip('AB',[731000001,732000001])]
    spec=dict(purpose='formal',files=files,matches=matches,budget='K48-only',category='secondary paired budget, not the common cap or strict',
        criteria='Both new batches, each paired bootstrap 95% lower bounds above 50% wins and 0 net. Sensitivity over all 28 endpoints. No repeats.',
        timing=dict(seed=730000001,n=200,criteria='mean thread CPU and wall at most complete K48, after warmup on 1200 fixed public views'))
    match.register(out,spec)
    print('secondary',digest(out/'protocol.json'),flush=True)
def run():
    p=match.protocol(out)['spec'];c=p['matches'][0]['first'];path=out/'timing.json'
    if not path.exists():
        require(not list(out.glob('*/games.jsonl')),'clock required first')
        dev.make=search.make
        dev.clock({'V12':c},p['timing']['seed'],p['timing']['n'],path,('K48',))
    t=read(path)
    require(t['config']['V12']==c and len(t['rows'])==1200,'clock')
    eligible=all(t['summary']['V12'][k]['mean_ms']<=t['summary']['K48'][k]['mean_ms'] for k in ['wall_ms','thread_cpu_ms'])
    save(out/'budget.json',dict(passed=eligible,timing=digest(path)))
    require(eligible,'K48 time cap exceeded')
    print('passed',match.run(out,8)['passed'],flush=True)
if __name__=='__main__':
    if sys.argv[1]=='register':register()
    else:run()
