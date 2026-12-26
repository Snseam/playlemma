"""Independent checks. Public-action tree recursion vs sequence-form backup."""
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations
from math import isclose
from numpy import array as garray
from hashlib import sha256
import json
from pp45.engine import State, DECK, remove, show
from pp45.player import View, label
from .endgame import ranges, public_root, prefix, Game
from .run import HERE, SEEDS
from v12.deep import choose, HASH


def physical(h):
    # Distinguish physical card indices. Replay both 15-card hands forward.
    played = [tuple(c for i,m in h if i==p for c in m.cards) for p in (0,1)]
    pool = remove(DECK, played[0]+played[1])
    cnt = Counter()
    n0,n1 = (15-len(a) for a in played)
    ids = range(len(pool))
    for i in combinations(ids,n0):
        a = tuple(pool[k] for k in i)
        for j in combinations([k for k in ids if k not in i],n1):
            cnt[a,tuple(pool[k] for k in j)] += 1
    for hands,w in cnt.items():
        s=State(tuple(tuple(sorted(a+b)) for a,b in zip(played,hands)), h[0][0])
        for p,move in h:
            if p!=s.turn or move not in s.actions():
                break
            s=s.play(move)
        else:
            assert s==public_root(h,hands)
            yield hands,w


def direct(h, records, p):
    frozen = lru_cache(None)(choose)
    def recurse(worlds):
        # Group by the responding player's view only after observing all
        # forced/frozen actions. Never compare best moves separately by world.
        base=[0,0]
        groups=defaultdict(list)
        for s,w in worlds:
            while s.winner is None:
                v=View.from_state(s)
                if len(v.actions)>1 and s.turn==p:
                    groups[v].append((s,w))
                    break
                s=s.play(v.actions[0 if len(v.actions)==1 else frozen(v)])
            if s.winner is not None:
                base[0]+=w*s.scores[p]
                base[1]+=w*(1 if s.winner==p else -1)
        for v,group in groups.items():
            z=[recurse([(s.play(m),w) for s,w in group]) for m in v.actions]
            for k in range(2):
                base[k]+=max(a[k] for a in z)
        return base
    total=sum(records.values())
    return [a/total for a in recurse((public_root(h,hands),w) for hands,w in records.items())]


def check_policy(case, g, key, fixed, goal, raw):
    # Reload saved behavioral strategies and recover their realization weights.
    policy={}
    for p,hand,history,legal,probs in raw[key]:
        k=p,hand,tuple(history)
        assert k not in policy and min(probs)>=0 and isclose(sum(probs),1)
        policy[k]=legal,probs
    for p,pl in enumerate(g.players):
        x=fixed[p].astype(float)*0
        x[0]=1.
        for v,(parent,ids) in pl.info.items():
            if x[parent]==0:
                continue
            legal,z=policy.pop((p,show(v.hand),tuple(label(m) for _,m in v.history[len(g.history):])))
            assert legal==[label(m) for m in v.actions]
            x[list(ids)]=x[parent]*garray(z)
        gain=float(g.grad(p,fixed[1-p],goal)@(x-fixed[p])/g.weight)
        assert isclose(gain,case[key]['trained']['256'][p],abs_tol=1e-10)
    assert not policy


def main():
    report=json.loads((HERE/'results.json').read_text())
    assert report['protocol']==HASH
    assert [a['seed'] for a in report['cases']]==SEEDS
    verified=[]
    for case in report['cases']:
        seed=case['seed']
        raw=(HERE/f'{seed}.json').read_bytes()
        assert sha256(raw).hexdigest()==case['trained_sha256']
        if seed not in (746000003,746000078,746000023):
            continue
        h=prefix(seed)
        records=dict(ranges(h))
        if seed!=746000023:
            assert dict(physical(h))==records
        g=Game(h)
        fixed=[pl.policy(choose) for pl in g.players]
        for p in (0,1):
            res=direct(h,records,p)
            for k,key in enumerate(('net','sign')):
                x=case[key]['deep']['bounds']
                assert isclose(res[k], x[1] if p==0 else -x[0], abs_tol=1e-12)
        for k,key in enumerate(('net','sign')):
            assert g.audit(fixed,k)==case[key]['deep']
            check_policy(case,g,key,fixed,k,json.loads(raw))
        verified.append(seed)
        print('OK',seed,flush=True)
    print('All policies hashed. Independently solved',verified)


if __name__=='__main__':
    main()
