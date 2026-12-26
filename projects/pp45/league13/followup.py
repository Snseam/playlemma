from . import arena
from .adaptive import Adaptive
from .formal import plan,D,digest,write,read,ROOT,evaluate
from .trees import seeds
from v13.compact import Specialist
from v12.deep import choose
def init(config):
    arena.actors=dict(league=Adaptive(**config),deep=choose,specialist=Specialist())
def freeze():
    p=plan();assert p==read(D/'protocol.json')
    for file in ('adaptive.py','followup.py','paired_local.py'):
        k='league13/'+file;p['files'][k]=digest(ROOT/k)
    p.update(pairs=[['C',758000001,1024],['D',759000001,1024]],prefixes=seeds(760000001,32),
        scope='Exploratory follow-up. Predefined TV 0.25; independent new paired decks. Do not pool with A/B. Same separate reporting. No equal cost claim.')
    return p
if __name__=='__main__':
    p=freeze();dest=D/'followup.json'
    if not dest.exists():write(dest,p)
    assert read(dest)==p
    print(digest(dest),flush=True)
    arena.init=init
    paths=arena.run(D/'next',p['config'],p['pairs'],workers=7)
    out={file.stem:evaluate([file]) for file in paths}
    out['combined']=evaluate(paths);write(D/'next-results.json',out)
    print(out['combined'],flush=True)
