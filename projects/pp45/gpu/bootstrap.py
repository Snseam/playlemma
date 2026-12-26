"""Build benchmark/label workers on the existing Linux host without pip."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import subprocess, json, os, struct, sys
from challenge.model import weights

def build():
    for name in ('challenge/cache','compact/cache','gpu_data','gpu/cache','runfast/cache'):
        Path(name).mkdir(exist_ok=True,parents=True)
    jobs=[('challenge/'+name+'.cpp','challenge/cache/'+name+'.so') for name in ('student','sim','reader','posterior')]
    jobs += [('challenge/teach.cpp','challenge/cache/teach'),
             ('challenge/student.cpp','compact/cache/player.so'),
             ('compact/light.cpp','compact/cache/light.so'),
             ('runfast/infer.cpp','runfast/cache/infer.so')]
    src=Path("compact/light.cpp").read_text()
    dst=Path("compact/cache/combined.cpp")
    dst.write_text('#include "../fast.cpp"\nconst float *params=nullptr;\n'
        'inline float student(H h,H p,int n,Move m,const Pass& s,Move a){ return fast_value(params,h,p,n,m,s,a); }\n'
        +src[src.index("struct Observation"):])
    jobs.append((str(dst),'compact/cache/quick.so'))
    def compile(job):
        source,out=job
        args=['g++','-O3','-march=native','-std=c++17','-ffp-contract=off']
        if out.endswith('.so'):args+=['-shared','-fPIC']
        subprocess.run([*args,source,'-o',out],check=True)
        print('built',out,flush=True)
    with ThreadPoolExecutor(5) as pool:list(pool.map(compile,jobs))

def make_labels(n,shards):
    raw=weights(True)
    Path("challenge/cache/teacher.bin").write_bytes(struct.pack("<140417f",*raw))
    def label(job):
        name,seed,count,k=job
        out=Path("challenge/cache")/(name+'.bin')
        subprocess.run(['challenge/cache/teach','challenge/cache/teacher.bin',str(out)+'.tmp',str(seed),str(count),str(k)],check=True)
        os.replace(str(out)+'.tmp',out)
        print('ready',str(out),out.stat().st_size,flush=True)
        return dict(name=name,seed=seed,deals=count,top=k,sha256=sha256(out.read_bytes()).hexdigest())
    jobs=[('smoke',1201,1000,12)]+[('data'+str(i),23019+i,n,14) for i in range(shards)]
    with ThreadPoolExecutor(6) as pool:rows=list(pool.map(label,jobs))
    Path('gpu_data/teachers.json').write_text(json.dumps(rows,indent=2))

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('--labels',action='store_true')
    ap.add_argument('--deals',type=int,default=25000)
    ap.add_argument('--shards',type=int,default=5)
    ap.add_argument('--skip-build',action='store_true')
    a=ap.parse_args()
    if not a.skip_build:build()
    if a.labels:make_labels(a.deals,a.shards)
