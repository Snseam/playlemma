"""Reconstruct the packed game in the independent CPU recurrence and compare GPU curves."""
from .trees import D,Game,np,ProcessPoolExecutor,write
from side_v13.endgame import Sequences
from v13.evidence import read
def single(file):
    with np.load(file) as z:
        game=object.__new__(Game);game.idx=z['idx'];game.values=z['pay'].astype('i8')
        game.weight=int(z['mass']);game.players=[];hist=[]
        for p in ('0','1'):
            pl=Sequences();s=z['a'+p];d=z['d'+p];h=z['league'+p]
            for depth,row in zip(d,s):
                parent=int(row[0]);ids=tuple(int(i) for i in row[1:] if i>=0)
                pl.groups[int(depth),len(ids)].append((parent,ids))
            pl.depth=[0]*h.shape[1];pl.finish()
            game.players.append(pl);hist.append(h.mean(0))
        _,curve=game.train(goal=0,rounds=256)
        values=[]
        for goal in (0,1):
            game.values=game.values.astype(float)
            if goal:game.values[0]+=game.values[1]*.1
            x=[a.realize(np.zeros(a.n)) for a in game.players]
            for p,pl in enumerate(game.players):
                reg=np.zeros(pl.n)
                other=x[1-p] if not goal else .8*x[1-p]+.2*hist[1-p]
                pl.backup(game.grad(p,other,0),reg);x[p]=pl.realize(reg)
            values.extend([game.audit(x,0)['nashconv']/2,sum(game.grad(p,hist[1-p],0)@x[p] for p in [0,1])/(2*game.weight)])
        return [curve[8]['nashconv']/2,*values,curve[32]['nashconv']/2,curve[256]['nashconv']/2]
if __name__=='__main__':
    files=sorted((D/'pack').glob('*.npz'))
    with ProcessPoolExecutor(5) as pool:a=np.mean(list(pool.map(single,files)),0)
    report=read(D/'gpu.json')['runs']
    gpu=[report['safe']['curve']['8'][0],*report['safe']['curve']['1'],*report['pool']['curve']['1'],report['safe']['curve']['32'][0],report['safe']['curve']['256'][0]]
    print(a,gpu)
    # Report the first-iteration discrepancy separately, including all unrounded values.
    write(D/'solver-check.json',dict(games=len(files),cpu=a.tolist(),gpu=gpu,max_error=float(abs(a-gpu).max()),within_2e_minus_6=(abs(a-gpu)<=2.e-6).tolist()))
    np.testing.assert_allclose(a[[0,5,6]],np.array(gpu)[[0,5,6]],atol=2.e-6,rtol=0)
