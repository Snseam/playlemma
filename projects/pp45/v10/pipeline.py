"""Run the CPU producer and a disjoint GPU workload in a bounded stage."""
import argparse,subprocess,sys,shutil,fcntl
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from time import monotonic
import json,os
ROOT=Path(__file__).resolve().parents[1]

def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n');os.replace(temp,path)

def parallel(commands,root=ROOT,tag='pipeline',env=None):
    folder=root/'gpu_data'/tag
    folder.mkdir(exist_ok=True,parents=True)
    guard=(folder/'stage.lock').open('a+')
    try:fcntl.flock(guard.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        guard.close()
        raise RuntimeError('Stage already running: '+tag)
    start=monotonic()
    def one(item):
        key,cmd=item
        with (folder/(key+'.log')).open('a') as f:
            t=monotonic()
            child=subprocess.Popen(cmd,cwd=root,stdout=f,stderr=subprocess.STDOUT,env=env,pass_fds=(guard.fileno(),))
            save(folder/(key+'-running.json'),dict(command=cmd,pid=child.pid))
            code=child.wait()
            data=dict(command=cmd,pid=child.pid,exit=code,start=t-start,end=monotonic()-start)
            save(folder/(key+'-last.json'),data)
            return key,data
    with guard, ThreadPoolExecutor(len(commands)) as pool:
        result=dict(pool.map(one,commands.items()))
    if any(v['exit'] for v in result.values()):raise RuntimeError('Failed producer or consumer: '+str(result))
    save(folder/'overlap.json',dict(commands=result,wall_s=monotonic()-start))
    return result

def cmd(module,*args):return [sys.executable,'-B','-m',module,*map(str,args)]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('stage',choices=['producer','audit','post'])
    a=ap.parse_args()
    env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
    if a.stage=='producer':
        # Compile once before multiple processes might publish the same binary.
        from .generate import build as build_generator
        from .features import build as build_encoder
        build_generator()
        build_encoder()
        # Independent of V10 data. Consume the previous frozen V9 corpus immediately.
        tasks=dict(canonical=cmd('v10.generate','--shards',6,'--deals',12000,'--workers',5,
                  '--seed',310000001,'--out','v10/cache/canonical'),
            validation=cmd('v10.generate','--shards',1,'--deals',1800,'--workers',1,
                  '--seed',311000001,'--out','v10/cache/valid'),
            first=cmd('gpu.relabel','--fast','--resume','--deals',6144,'--worlds',96,
                  '--start',181000001,'--workers',2,'--batch-deals',64,'--output','gpu_data/relabel-v10'))
    elif a.stage=='audit':
        tasks=dict(teacher=cmd('v10.teacher_extra','--resume'),
             audit=cmd('gpu.relabel','--fast','--start',185100001,'--deals',3072,'--worlds',256,
                   '--top',14,'--extra',2,'--workers',5,'--batch-deals',64,'--output','v10/cache/search-audit','--resume'))
    else:
        tasks=dict(fleet=cmd('v10.fleet_train','--archive','gpu/cache/fleet13k.tar.zst','--resume'),
                   replay=cmd('v10.search_labels','--audit'))
    parallel(tasks,tag='concurrent-'+a.stage,env=env)
    if a.stage=='producer':
        for folder,key in [('canonical','manifest'),('valid','validation')]:
            shutil.copyfile(ROOT/'v10/cache'/folder/'manifest.json',ROOT/'v10_data'/(key+'.json'))
    if a.stage=='audit':
        shutil.copyfile(ROOT/'v10/cache/search-audit/generate.json',ROOT/'v10_data/audit-samples.json')
    print('completed',a.stage,flush=True)
if __name__=='__main__':main()
