"""Recover complete public histories for cached CUDA rollouts, checking exact feature bytes."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from hashlib import sha256
import json,time
import numpy as np
from random import Random
from pp45.engine import deal
from pp45.player import View
from compact.policy import network
from compact.standalone import choose
from challenge.match import native
from .features import encode

def recover(item):
    seed,positions=item
    state=deal(seed); rng=Random(seed+950331)
    at={x['ply']:x for x in positions}
    out={}
    while state.winner is None and len(out)<len(positions):
        v=View.from_state(state)
        pos=len(v.history)
        if pos in at:
            r=at[pos];ids=r['actions']
            from dataclasses import replace
            sub=replace(v,actions=tuple(v.actions[j] for j in ids))
            v9,_,feat=network('v8-6.bin').infer(sub,(),len(ids),True)
            ka=native(sub,(),True)[0]
            assert len(v.hand)==r['own_cards'] and v.opp_n==r['opponent_cards']
            out[pos]=(*encode(v,ids),np.asarray([ka,v9],dtype='f').T.copy(),bytes(feat))
        if len(v.actions)==1:i=0
        else:
            i=choose(v)
            if rng.random()<.14:
                q=network('v8-6.bin').infer(v)[0]
                i=rng.choice(sorted(range(len(q)),key=lambda j:-q[j])[:5])
        state=state.play(v.actions[i])
    return [out[r['ply']] for r in positions]

def main():
    import sys
    extra='--extra' in sys.argv
    root=Path('v10/cache/search-extra' if extra else 'gpu_data/relabel-v10')
    name='search2' if extra else 'search'
    if '--third' in sys.argv:root,name=Path('v10/cache/search-third'),'search3'
    if '--audit' in sys.argv:root,name=Path('v10/cache/search-audit'),'audit'
    rep=json.loads((root/'generate.json').read_text())
    assert sha256((root/'groups.jsonl').read_bytes()).hexdigest()==rep['groups_sha256']
    assert sha256((root/'search.bin').read_bytes()).hexdigest()==rep['sha256']
    rows=np.memmap(root/'search.bin',mode='r',dtype='<f4').reshape(-1,391)
    jobs=defaultdict(list)
    for line in (root/'groups.jsonl').read_text().splitlines():
        obj=json.loads(line);jobs[obj['seed']].append(obj)
    index=0
    from contextlib import ExitStack
    start=time.perf_counter()
    with ProcessPoolExecutor(6) as pool:
        for split in ('train','validation'):
            folder=Path('v10/cache')/name/split
            folder.mkdir(parents=True,exist_ok=True)
            tasks=[(seed,p) for seed,p in jobs.items() if p[0]['split']==split]
            info=dict(groups=0,events=0,rows=0,source=rep['sha256'],split=split)
            with ExitStack() as stack:
                streams={k:stack.enter_context((folder/(k+'.bin')).open('wb')) for k in
                         ('ranks','hist','global','actions','q','results','sizes')}
                for groups in pool.map(recover,tasks,chunksize=10):
                    for ranks,hist,glob,acts,q,feat in groups:
                        n=len(acts)
                        old=rows[index:index+n]
                        if old[:,7:].tobytes()!=feat or not np.allclose(old[:,1],q[:,1],atol=1e-6):
                            raise ValueError(('public replay mismatch',index))
                        for k,x in zip(('ranks','hist','global','actions','q','results'),(ranks,hist,glob,acts,q,old[:,2:4])):
                            streams[k].write(np.asarray(x,dtype='<f4').tobytes())
                        streams['sizes'].write(np.array([len(hist),n],dtype='<i4').tobytes())
                        index+=n;info['groups']+=1;info['events']+=len(hist);info['rows']+=n
            assert index==(rep['split_row'] if split=='train' else rep['rows'])
            (folder/'meta.json').write_text(json.dumps(info,indent=2))
            print(split,info,time.perf_counter()-start,flush=True)
    (Path('v10_data')/(name+'-recovered.json')).write_text(json.dumps(dict(checked_features=index,groups=rep['all']['groups'],source=rep['sha256'],seconds=time.perf_counter()-start),indent=2))
if __name__=='__main__':main()
