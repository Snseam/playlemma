"""Paired A/B. One mixed root batch producer, one concurrent opening labeler."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter,time
from hashlib import sha256
from statistics import median
from pp45.arena import save
import subprocess,sys,os,json
ROOT=Path('v11_data/throughput')
def main():
    ROOT.mkdir(exist_ok=False,parents=True)
    src=Path('v11/open.py').read_text()
    assert 'start=661000001;blocks=96' in src
    def run(which,tag,deals):
        d=ROOT/tag
        if which=='mixed':
            cmd=[sys.executable,'-B','-m','gpu.relabel','--fast','--start','662000001','--workers','6','--batch-deals','64','--deals',str(deals),'--worlds','256','--top','10','--extra','2','--output',str(d)]
        else:
            changed=src.replace('v11_data/open',str(d)).replace('start=661000001;blocks=96;size=64;worlds=192;top=8',f'start=662100001;blocks={deals//64};size=64;worlds=192;top=8').replace('train_blocks=84','train_blocks=0')
            cmd=[sys.executable,'-B','-c',changed.replace('Path(__file__)','Path("v11/open.py")')]
        t=perf_counter()
        with (ROOT/(tag+'.log')).open('w') as f:
            subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
        e=perf_counter()-t
        if which=='mixed':
            r=json.loads((d/'generate.json').read_text())
            h=r['sha256'];n=r['all']['trajectories']
        else:
            r=json.loads((d/'done.json').read_text())
            h=sha256(''.join(r['hashes']).encode()).hexdigest();n=r['rollouts']
        return dict(elapsed=e,sha256=h,rollouts=n)
    report=dict(gpu='T4',method='6 CPU workers + CUDA mixed-trajectory labels, independent opening producer and CUDA labels, includes both process launches, no compilation. Same work replayed. Never counted as new training data.',trials=[])
    with (ROOT/'telemetry.csv').open('w') as stream:
        proc=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,utilization.gpu,memory.used,power.draw','--format=csv,noheader,nounits','-lms','500'],stdout=stream)
        try:
            run('mixed','warm',64);run('opening','warm-open',64)
            with ThreadPoolExecutor(2) as pool:
                for turn in range(3):
                    for mode in (('serial','parallel') if turn%2==0 else ('parallel','serial')):
                        t=time();key=str(turn)+'-'+mode
                        if mode=='serial':
                            m=run('mixed',key+'-mixed',256)
                            o=run('opening',key+'-open',384)
                        else:
                            f=pool.submit(run,'mixed',key+'-mixed',256)
                            o=run('opening',key+'-open',384)
                            m=f.result()
                        end=time()
                        r=dict(turn=turn,mode=mode,begin=t,end=end,elapsed=end-t,mixed=m,opening=o,rate=(m['rollouts']+o['rollouts'])/(end-t))
                        report['trials'].append(r);print(r,flush=True);save(ROOT/'progress.json',report)
        finally:proc.terminate();proc.wait()
    for k in ('mixed','opening'):
        if len({r[k]['sha256'] for r in report['trials']})!=1:raise ValueError('nonidentical labels')
    for k in ('serial','parallel'):
        report[k]=median(r['elapsed'] for r in report['trials'] if r['mode']==k)
    report['speedup']=report['serial']/report['parallel']
    save(ROOT/'report.json',report)
    print('OK',report['speedup'],flush=True)
if __name__=='__main__':main()
