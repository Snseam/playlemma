"""Single precommit per budget. Two disjoint blocks per frozen candidate."""
from .screen import student
from .match import register,digest,ROOT,save
from . import accelerator
from v11 import fast11,posterior
import json,sys
D=ROOT/'v12_data'
BATCHES={'pure':(721000001,722000001,24576),'strict':(723000001,724000001,4096),'time':(725000001,726000001,4096)}
def lock(c):
    mode=c['mode'];out=D/('formal-'+mode);paths=[ROOT/p for p in ('compact_data/small-5.bin','compact_data/v8-6.bin','compact/cache/player.so','challenge/cache/sim.so','challenge/cache/model.js','v11_data/selected/filter.npz','v11_data/selected/player.json','v11/cache/root11.so','v12/policy.py','v12/accelerator.py','v12/accelerator.cpp','v12/reverse.py','v12/reverse.cpp','v12/contest.py','v12/dev.py','v12/lock.py','gpu/sample_fast.py','gpu/cache/sample_fast.so','challenge/stats.py','challenge/student.py','challenge/match.py','challenge/sim.cpp','challenge/model.py','challenge/student.cpp','challenge/encode.hpp','challenge/rules.hpp','compact/nine.py','compact/fast.cpp','compact/policy.py','v10/measure.py','compute/timing.py','pp45/engine.py','pp45/player.py','pp45/belief.py',c['root'])]
    paths.extend(ROOT/p for p in ('v12/search.py','v12/campaign.py','v12/match.py',c['roller']))
    paths.extend([accelerator.build(),fast11.build(),posterior.build(),ROOT/'v11/cache/ending.so'])
    paths.extend(ROOT/'v11'/p for p in ('policy.py','filter.py','posterior.cpp','posterior.py','ending.cpp','ending.py','fast11.cpp','fast11.py'))
    if c.get('likelihood'):
        from .reverse import lib
        from pathlib import Path
        paths.append(Path(lib()[0]._name))
    a,b,n=BATCHES[mode];matches=[]
    for op in ('K48','V11'):
        for batch,seed in zip('AB',(a,b)):
            matches.append(dict(name=op+'-'+batch,batch=batch,first=c,second=dict(model=op,mode=mode),seed=seed,deals=n))
    spec=dict(purpose='formal',files={str(p.relative_to(ROOT)):digest(p) for p in paths},matches=matches,
        criteria='Each opponent and batch: both two-sided deal bootstrap 95% lower bounds > .50 wins and > 0 net. All 12 must pass. Additional familywise sensitivity 24 endpoints at 1-.05/24. No optional stopping.',
        timing=dict(seed=727000001,n=200,criteria='time only: mean thread CPU and wall <= both opponents; full nonforced calls. 20ms descriptive.'),
        budget=mode,rollouts='strict: at most 48 legal hypotheses x top 5, no cut or solver, direct finish allowed. Singleton enumeration. Pure: raw network argmax.')
    register(out,spec);print(mode,digest(out/'protocol.json'),flush=True)

def run(mode):
    from . import match,dev,search
    from .contest import require
    from .audit import read
    out=D/('formal-'+mode)
    c=read(D/'dev'/dict(strict='newstrict',time='new11')[mode]/'plan.json')['a']
    lock(c)
    spec=match.protocol(out)['spec']
    if mode=='time':
        timing=out/'timing.json'
        if not timing.exists():
            require(not list(out.glob('*/games.jsonl')),'timing must precede matches')
            dev.make=search.make
            dev.clock({'V12':c},spec['timing']['seed'],spec['timing']['n'],timing)
        t=read(timing)
        require(t['config']['V12']==c,'timed configuration')
        passed=all(t['summary']['V12'][k]['mean_ms']<=t['summary'][op][k]['mean_ms'] for k in ['thread_cpu_ms','wall_ms'] for op in ('V11','K48'))
        save(out/'budget.json',dict(timing=digest(timing),passed=passed))
        require(passed,'Time budget exceeded')
    r=match.run(out,8)
    print(mode,r['passed'],flush=True)
if __name__=='__main__':
    for mode in sys.argv[1:]:run(mode)
