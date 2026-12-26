"""Produce independent V11/V9 development games on a T4. Never use for the time gate."""
import argparse
from hashlib import sha256
from pathlib import Path
import json,multiprocessing,subprocess,time
from .parallel import split,play,ProcessPoolExecutor
from .batch import ending,save,verify
from .posterior import build
CONFIG_SHA='3b62b7809ec422f7619cf9e03c9b58f19d01dbca5467ebd78e3e3fb5e6a3148c'

def generate(start,deals,workers,out):
    if start<665000001 or start+deals>667000000 or deals<256 or deals%256:
        raise ValueError('Use development seeds 665000001..666999999 and multiples of 256 deals')
    path=Path('v11_data/selected/player.json')
    if sha256(path.read_bytes()).hexdigest()!=CONFIG_SHA:raise ValueError('Unregistered policy')
    plan=dict(start=start,deals=deals,batch=256,workers=workers,cfg=json.loads(path.read_text()),
              source=sha256(Path(__file__).read_bytes()).hexdigest(),purpose='Development only')
    shards=split(plan,workers)
    out.mkdir(exist_ok=False,parents=True)
    save(out/'plan.json',plan)
    build();ending.build()
    begin=time.perf_counter()
    with (out/'telemetry.csv').open('w') as log:
        mon=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,utilization.gpu,memory.used,power.draw',
                              '--format=csv,noheader,nounits','-lms','500'],stdout=log)
        try:
            with ProcessPoolExecutor(workers,mp_context=multiprocessing.get_context('spawn')) as pool:
                blocks=list(pool.map(play,shards))
            elapsed=time.perf_counter()-begin
        finally:mon.terminate();mon.wait()
    pairs=[pair for block,_ in blocks for pair in block]
    if len(pairs)!=deals or any(p[0]['seed']!=start+i for i,p in enumerate(pairs)):raise ValueError('Missing or out-of-order games')
    audit=verify(pairs)
    journal=out/'games.jsonl'
    with journal.open('x') as f:
        for pair in pairs:f.write(json.dumps(pair,separators=(',',':'))+'\n')
    totals={k:sum(x[k] for _,x in blocks) for k in blocks[0][1]}
    result=dict(elapsed=elapsed,games_per_second=2*deals/elapsed,with_audit_seconds=time.perf_counter()-begin,
                totals=totals,audit=audit,sha256=sha256(journal.read_bytes()).hexdigest())
    save(out/'report.json',result)
    print('GAMES_OK',deals,workers,round(result['games_per_second'],2),result['sha256'],flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--start',type=int,default=665000001)
    ap.add_argument('--deals',type=int,default=4096)
    ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--out',type=Path,default=Path('v11_data/games'))
    a=ap.parse_args()
    generate(a.start,a.deals,a.workers,a.out)
