import gzip,json,sys,time
from concurrent.futures import ProcessPoolExecutor
from .inputs import D,BASE,records,lib,np,sha
def build(workers=4):
    lib()
    t=time.monotonic()
    path=BASE/'v13_data/traces.gz'
    assert sha(path)==json.loads((path.parent/'inputs.json').read_text())['sha']
    games=[g for line in gzip.open(path) for g in json.loads(line)]
    parts=[]
    with ProcessPoolExecutor(workers) as pool:
        for i,p in enumerate(pool.map(records,[games[j:j+128] for j in range(0,len(games),128)])):
            parts.append(p)
            if i%16==15:print(i+1,round(time.monotonic()-t,2),flush=True)
    x,m=[np.concatenate(a) for a in zip(*parts)]
    np.save(D/'cache/x.npy',x);np.save(D/'cache/m.npy',m)
    print(len(x),time.monotonic()-t,flush=True)
if __name__=='__main__':build(int(sys.argv[1]))
