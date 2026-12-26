"""Opening labels in parallel with CPU self-play. Preserve paired outcomes."""
from pathlib import Path
from hashlib import sha256
from time import perf_counter
from concurrent.futures import ThreadPoolExecutor
from pp45.engine import deal
from pp45.player import View
from gpu.sample_fast import sample_hands
from gpu.bulk import Bulk
from compact.policy import network
from dataclasses import replace
from pp45.arena import save
import numpy as np

def batch(start,size,worlds,top):
    net=network('v8-6.bin');jobs=[];data=[]
    for seed in range(start,start+size):
        v=View.from_state(deal(seed))
        q=net.infer(v)[0];ids=sorted(range(len(q)),key=lambda i:-q[i])[:top]
        hands=sample_hands(v.hand,v.opp_n,v.history,v.seat,worlds)
        if len(hands)!=worlds:raise ValueError(seed)
        jobs.append((v,ids,hands))
        x=net.infer(replace(v,actions=tuple(v.actions[i] for i in ids)),(),len(ids),True)[2]
        data.append((seed,ids,[q[i] for i in ids],np.frombuffer(bytes(x),dtype='<f4').reshape(-1,384)))
    return jobs,data

def main():
    out=Path('v11_data/open');out.mkdir(exist_ok=True)
    start=661000001;blocks=96;size=64;worlds=192;top=8
    if (out/'plan.json').exists():raise FileExistsError('Do not duplicate')
    plan=dict(start=start,deals=blocks*size,train_blocks=84,worlds=worlds,top=top,batch_size=size,
        source=sha256(Path(__file__).read_bytes()).hexdigest(),policy='Frozen V9 root and small-5, first move only.')
    save(out/'plan.json',plan)
    t=perf_counter();gpu=Bulk(chunk_size=8192);counts=[];digs=[]
    with ThreadPoolExecutor(1) as pool:
        f=pool.submit(batch,start,size,worlds,top)
        for k in range(blocks):
            jobs,groups=f.result()
            if k+1<blocks:f=pool.submit(batch,start+(k+1)*size,size,worlds,top)
            outputs=gpu.evaluate(jobs)
            rows=[];values=[]
            for (seed,ids,q,x),yy in zip(groups,outputs,strict=True):
                pts=np.array([yy[i][0] for i in ids],dtype=np.int8)
                wins=np.array([yy[i][1] for i in ids],dtype=np.int8)
                rows.append(np.column_stack([np.full(len(ids),len(ids)),q,pts.mean(1),wins.mean(1),np.full(len(ids),15),np.zeros(len(ids)),np.arange(len(ids)),x]).astype('<f4'))
                values.append(np.stack([pts,wins],axis=1))
            path=out/f'{k:03d}.npz'
            np.savez(path,rows=np.concatenate(rows),outcomes=np.concatenate(values))
            digs.append(sha256(path.read_bytes()).hexdigest())
            counts.append(sum(len(x) for x in rows)*worlds)
            save(out/'progress.json',dict(blocks=k+1,rollouts=sum(counts),elapsed=perf_counter()-t,hashes=digs))
            print(k+1,sum(counts),round(perf_counter()-t,2),flush=True)
    save(out/'done.json',dict(plan=plan,rollouts=sum(counts),elapsed=perf_counter()-t,hashes=digs))
if __name__=='__main__':main()
