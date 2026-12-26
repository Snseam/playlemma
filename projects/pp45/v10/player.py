"""Offline public PP45 deployment. Supports compact V9, M-deep and L-deep."""
import argparse,os,json
from .policy import ROOT,make,config
from pp45.engine import deal,show
from pp45.player import View,label
from functools import lru_cache
from threading import RLock

LOCK=RLock()

@lru_cache(maxsize=3)
def load(name):
    if name=='V9':return make(config(name))
    if name not in ('M-deep','L-deep'):raise ValueError(name)
    return make(json.loads((ROOT/'v10_data/devspec2.json').read_text())[name])

def choose(v,name='L-deep'):
    if not isinstance(v,View) or not v.actions:raise ValueError('Expected a nonterminal public view')
    with LOCK:return load(name)(v)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--build',action='store_true')
    ap.add_argument('--player',choices=['M-deep','L-deep','V9'],default='L-deep')
    ap.add_argument('--seed',type=int,default=649100001)
    a=ap.parse_args()
    if a.build:
        from compact.standalone import build
        from gpu.sample_fast import build as build_sampler
        from .features import build as build_features
        from .native import build as build_native
        build();build_sampler();build_features();build_native()
    # Keep V9's native continuation on its own image when both are present.
    from compact.quick import fast
    fast()
    s=deal(a.seed)
    while s.winner is None:
        v=View.from_state(s)
        name=a.player if s.turn==0 else 'V9'
        idx=choose(v,name)
        print(name,'座位',v.seat,'手牌',show(v.hand),'对方余牌',v.opp_n,'选择',label(v.actions[idx]))
        s=s.play(v.actions[idx])
    print('得分',s.scores)

if __name__=='__main__':main()
