"""Independent post-freeze verification of all V9 decisions with inference files only.

Run from the repository root with python3.12 -B -m research.guandan.v9_audit.
The frozen match program and original policy artifacts are not modified.
"""
import argparse
import datetime
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from research.guandan.v9.build import CACHE, BENCH, ROOT, digest

REPLAY = r"""
import sys,os,json
sys.path.insert(0,os.getcwd())
class Restricted:
    def find_spec(self,fullname,*args):
        if fullname.split('.')[0] in ('torch','numpy','benchmarks','engines','gd_research_model','gd_research_encoder') or fullname.endswith(('.search','.generate','.train')):
            raise RuntimeError(fullname)
sys.meta_path.insert(0,Restricted())
from projects.guandan.game import deal
from research.guandan.v9.ensemble import Player
from research.guandan.v9.policy import decode
player=Player()
games=checked=forced=ranked=changed=lead_changes=follow_changes=0
for i,line in enumerate(sys.stdin):
    row=json.loads(line)
    assert i==row['index']
    for side,g in enumerate(row['games']):
        t=deal(91600001+i,2+i%13)
        for a in g['moves']:
            if t.turn%2==side:
                checked+=1
                obs=t.observe()
                if len(obs.moves)==1:
                    forced+=1
                    assert a==0
                else:
                    j,out,scores=player.rank(obs)
                    actual=obs.moves.index(decode(out[j*14:j*14+14]))
                    assert a==actual,(i,side,len(t.history),a,actual)
                    if len(scores)>1:
                        ranked+=1
                    if j:
                        changed+=1
                        if obs.target:follow_changes+=1
                        else:lead_changes+=1
            t=t.play(a)
        assert t.turn is None and list(t.order)==g['order'] and t.scores[side]==g['net']
        games+=1
assert games==3120
print(json.dumps(dict(games=games,verified_v9_decisions=checked,forced=forced,reranked=ranked,
  changed_from_prior=changed,leads_changed=lead_changes,responses_changed=follow_changes,
  blocked_imports=['numpy','torch','benchmarks','engines','search','train','generate'])))
"""

def main():
    if not __debug__:
        raise RuntimeError('Run with Python assertions enabled')
    assert digest(BENCH/'protocol.json')=='dbdece8537d2d7ae37583c7a0f484b4aee43fd1d470d9fa0ff7331c5ca5ef508'
    frozen=json.loads((BENCH/'protocol.json').read_text())['definition']['files']
    log=BENCH/'heldout-DanLM.jsonl'
    meta=json.loads((BENCH/'heldout-DanLM.json').read_text())
    assert digest(log)==meta['sha256']
    files=['projects/guandan/cards.py','projects/guandan/game.py']
    files+=['research/guandan/v8/'+x+'.hpp' for x in ['cards','policy','counter','value','belief']]
    files+=['research/guandan/v9/'+x for x in ['ensemble.py','policy.py','build.py','student.cpp','features.hpp','records.hpp']]
    files+=['benchmarks/guandan/v9/policy.bin','benchmarks/guandan/v9/s2/net-11.bin']
    args=argparse.ArgumentParser()
    args.add_argument('--save',action='store_true',help='write a new non-overwriting evidence file')
    save=args.parse_args().save
    clock=time.monotonic()
    CACHE.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir=CACHE) as folder:
        for name in files:
            target=Path(folder)/name
            target.parent.mkdir(exist_ok=True,parents=True)
            assert digest(ROOT/name)==frozen[name],name
            shutil.copyfile(ROOT/name,target)
        with log.open('r') as inp:
            data=subprocess.run([sys.executable,'-I','-B','-c',REPLAY],cwd=folder,stdin=inp,capture_output=True,text=True)
            if data.returncode:
                sys.stderr.write(data.stderr)
                raise RuntimeError('isolated replay failed')
        res=json.loads(data.stdout)
        assert res['verified_v9_decisions']==meta['results']['decisions'][0]
        print(res,flush=True)
        res.update(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),seconds=time.monotonic()-clock,
                   trace=digest(log),runtime={name:digest(ROOT/name) for name in files})
        path=BENCH/'isolated.json'
        if save:
            res['auditor']=digest(Path(__file__))
            with path.open('x') as f:
                json.dump(res,f,indent=2)
                f.write('\n')
        elif path.exists():
            old=json.loads(path.read_text())
            if any(value!=old[k] for k,value in res.items() if k not in ('utc','seconds')):
                raise ValueError('independent isolation result changed')
            print('matched the archived result')

if __name__=="__main__":
    main()
