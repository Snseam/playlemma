"""Candidate-only diagnosis on fleet validation labels, with no tuning or formal deals."""
from collections import defaultdict
import json,numpy as np
from .audit import D,read,ROOT,require,save
from .contest import deal,View,digest
from compact.policy import Player
from gpu.sample_fast import sample_hands
from .player import load_spec
from .search import make
def main():
    blocks=defaultdict(list)
    actor=Player(ROOT/'v12_data/imit/e7.bin')
    src=[]
    for k in [1,2]:
        d=ROOT/'fleet_v12_data'/f'labels{k}';meta=read(d/'generate.json')
        require(digest(d/'search.bin')==meta['sha256'] and digest(d/'groups.jsonl')==meta['groups_sha256'],'data')
        mat=np.memmap(d/'search.bin',dtype='<f4',mode='r').reshape(-1,391)
        offset=0
        for line in (d/'groups.jsonl').open():
            r=json.loads(line);m=r['rows'];rows=mat[offset:offset+m];offset+=m
            if r['split']=='train':continue
            require(r['seed']>=meta['validation_start'],'split')
            state=deal(r['seed'])
            for a in r['steps']:
                state=state.play(View.from_state(state).actions[a])
            v=View.from_state(state);q=actor.infer(v,(),0)[0];ids=r['actions']
            require(len(ids)==m and np.all(rows[:,0]==m),'rows')
            p=sorted(range(len(q)),key=q.__getitem__,reverse=True)
            net=rows[:,2];u=net+3*rows[:,3]
            best=ids[int(u.argmax())];i=ids.index(r['v11_action']);j=ids.index(r['k48_action'])
            record=[len(q),m,p[0] in ids,best in p[:3],best in p[:5],best in p[:8],net[i]-net[j],u[i]-u[j],u.max()-u[i]]
            for group in ['all',r['phase']]:blocks[group].append(record)
        require(offset==len(mat),'length')
        src.append(meta['sha256'])
    fields='legal candidates first_in_group top3_hit top5_hit top8_hit V11_minus_K48_net V11_minus_K48_utility best_minus_V11_utility'.split()
    result={key:dict(groups=len(rows),**dict(zip(fields,np.mean(rows,axis=0).tolist()))) for key,rows in blocks.items()}
    save(D/'candidate-diagnostics.json',dict(data=src,groups=result))
    print(json.dumps(result,indent=1))
if __name__=='__main__':main()
