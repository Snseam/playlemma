"""Prove that batched validation uses the same actions as the live player."""
from .trees import *
from .player import League,network,scores
from .encode import features
from .testgame import read
from v13.compact import Specialist
from v12.deep import choose
from pp45.engine import deal
from pp45.player import View
def main():
    fn=League();counter=0
    for seed in read(D/'test.json')[:6]:
        g=Game(prefix(seed))
        for pl in g.players:
            if not pl.info:continue
            vs=list(pl.info);q=scores(fn.net,np.stack([features(v) for v in vs]))
            for v,y in zip(vs,q):
                j=next((k for k,a in enumerate(v.actions) if a.cards==v.hand),int(np.argmax(y[:len(v.actions)])))
                assert fn(v)==j
                counter+=1
    s=deal(751000250)
    try:fn(s)
    except ValueError:pass
    else:raise AssertionError('accepted full state')
    print(counter,flush=True)
    write(D/'integrity.json',dict(positions=counter,rejects_full_state=True))
if __name__=='__main__':main()
