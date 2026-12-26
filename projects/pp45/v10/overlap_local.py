"""Mac producer/consumer scheduling test with real PP45 data and a frozen teacher."""
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse,time,sys,json,hashlib,statistics,os
from .pipeline import parallel
from .generate import generate,digest
from .policy import config,native_model,ROOT
import numpy as np
from pp45.arena import save

def cpu(out):
    rep=generate(out,317020001,shards=4,deals=500,workers=4)
    return dict(groups=rep['groups'],rows=rep['rows'],sha256=hashlib.sha256(
        ''.join(digest(p) for p in sorted(out.glob('shard-*/*.bin'))).encode()).hexdigest())

def score(folder):
    teacher=native_model(config('T-deep',tag='round3'))
    def load(key,n):
        return np.fromfile(folder/(key+'.bin'),dtype='<f4').reshape(-1,n)
    ranks=load('ranks',208).reshape(-1,13,16)
    hist=load('hist',64)
    global_x=load('global',32)
    actions=load('actions',128)
    ns=np.fromfile(folder/'sizes.bin',dtype='<i4').reshape(-1,2)
    t=a=0
    h=hashlib.sha256()
    for i,(nt,na) in enumerate(ns):
        h.update(teacher(ranks[i],hist[t:t+nt],global_x[i],actions[a:a+na]).tobytes())
        t+=int(nt);a+=int(na)
    if t!=len(hist) or a!=len(actions):raise ValueError('lengths')
    return dict(groups=len(ns),rows=a,sha256=h.hexdigest())

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--child',choices=['producer','consumer'])
    ap.add_argument('--root',type=Path)
    ap.add_argument('--name')
    args=ap.parse_args()
    if args.child:
        output=cpu(args.root/args.name) if args.child=='producer' else score(args.root/'prior/shard-00000')
        save(args.root/(args.name+'-'+args.child+'.json'),output)
        return
    with TemporaryDirectory(dir=ROOT/'v10/cache') as d:
        root=Path(d)
        generate(root/'prior',317030001,shards=1,deals=275,workers=1)
        def one(tag,concurrent):
            commands={n:[sys.executable,'-B','-m','v10.overlap_local','--child',n,'--root',d,'--name',tag]
                      for n in ('producer','consumer')}
            env={**os.environ,'PYTHONPATH':str(ROOT),'VECLIB_MAXIMUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
            t=time.monotonic()
            if concurrent:parallel(commands,root,tag,env)
            else:
                for n,c in commands.items():parallel({n:c},root,tag+n,env)
            return dict(seconds=time.monotonic()-t,**{n:json.loads((root/(tag+'-'+n+'.json')).read_text()) for n in commands})
        warm=one('warm',True)
        data=[]
        for i in range(3):
            row={}
            for key in (['serial','parallel'] if i%2==0 else ['parallel','serial']):
                r=one(str(i)+key,key=='parallel')
                if not all(r[n]==warm[n] for n in ('producer','consumer')):raise ValueError('work differs')
                row[key]=r['seconds']
            print(i,row,flush=True);data.append(row)
        s,p=[statistics.median(x[k] for x in data) for k in ('serial','parallel')]
        save(ROOT/'v10_data/overlap-local.json',dict(scope='Mac CPU only. Four native PP45 generators on 2000 new deals and one independent single-thread T-deep inference worker on a prior 275 deals. Includes interpreter startup, arrays and output hashes. One warm-up, alternating 3 matched repeats.',warmup=warm,trials=data,serial_median=s,parallel_median=p,speedup=s/p))
if __name__=='__main__':main()
