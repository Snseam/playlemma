from .evidence import *
from zipfile import ZipFile
from tempfile import TemporaryDirectory
import sys
def main():
    archive=ROOT.parent/'outputs/pp45-v13-player.zip'
    with TemporaryDirectory() as tmp,ZipFile(archive) as z:
        assert z.testzip() is None
        z.extractall(tmp)
        for k,h in read(Path(tmp)/'SHA256SUMS.json').items():assert digest(Path(tmp)/k)==h==digest(ROOT/k)
        games=[]
        for file in sorted(D.glob('formal/deep-*.jsonl')):
            groups=[json.loads(row)['games'] for row in file.open()]
            games.extend([p for p in groups if p[0]['steps']!=p[1]['steps']][:12])
        code="""from v12.player import build
from v13.compact import Specialist
from pp45.engine import deal
from pp45.player import View
import sys,json
build()
actor=Specialist();count=0
for pair in json.load(sys.stdin):
 for g in pair:
  s=deal(g['seed'])
  for i in g['steps']:
   v=View.from_state(s)
   if s.turn==g['seat'] and len(v.actions)>1:
    assert actor(v)==i
    count+=1
   s=s.play(v.actions[i])
  assert s.scores[g['seat']]==g['score']
print(count)"""
        a=subprocess.run([sys.executable,'-B','-c',code],cwd=tmp,text=True,input=json.dumps(games),capture_output=True)
        if a.returncode:raise RuntimeError(a.stderr[-1600:])
        info=dict(sha=digest(archive),games=len(games)*2,choices=int(a.stdout.splitlines()[-1]),passed=True)
        print(info);write(D/'portable.json',info)
if __name__=='__main__':main()
