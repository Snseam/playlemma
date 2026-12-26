from .trees import D,digest,write
from .arena import run
from .stats import evaluate
from v13.evidence import read,ROOT
from v13.verify import LOCK
def plan():
    assert digest(ROOT/'v13_data/protocol.json')==LOCK
    base=read(ROOT/'v13_data/protocol.json')['files']
    assert all(digest(ROOT/p)==h for p,h in base.items())
    files=[ROOT/'league13'/n for n in ['arena.py','stats.py','player.py','encode.py','formal.py','testgame.py','trees.py','audit.py','gpu_train.py']]
    files+=[D/s for s in ['choice.json','test.json','cal.json','gpu.json','safe.npz','pool.npz','guard.npz']]
    files.extend([ROOT/'side_v13/endgame.py',ROOT/'v13_data/protocol.json'])
    return dict(files={str(p.relative_to(ROOT)):digest(p) for p in files},config=dict(tag=read(D/'choice.json')['tag']),
      pairs=[['A',754000001,1024],['B',755000001,1024]],scope='No equal time claim. A and B must independently beat 50% wins and 0 net, pair bootstrap 95%, extra Bonferroni 8. Local primary net half NashConv paired reduction vs Specialist on 48 test prefixes. Win and deep secondary. No test selection.')
if __name__=='__main__':
    f=D/'protocol.json'
    if not f.exists():write(f,plan())
    p=read(f);assert plan()==p
    print(digest(f),flush=True)
    paths=run(D/'formal',p['config'],p['pairs'],workers=7)
    out={file.stem:evaluate([file]) for file in paths}
    out['combined']=evaluate(paths);write(D/'results.json',out)
    print(out['combined'],flush=True)
