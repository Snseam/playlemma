"""Offline PP45. Only a public View is accepted. Defaults to the verified pure network."""
from functools import lru_cache
from threading import RLock
from hashlib import sha256
from pathlib import Path
import argparse,json
from pp45.player import View,label
from pp45.engine import deal,show
from .search import make
ROOT=Path(__file__).resolve().parents[1]
LOCK=RLock()
HASHES={'pure':'7354035daaae07cec6696c72e7bff21c52636274c36bd090b45ffb8f2553a2ab',
        'strict':'5a83ccd001f431aec89dd2f688ff34c6c633681932f2d5e0be46a63a4542bf7c',
        'time':'845a0978b3b791bcf0a5a4e5b54f4d6c96857cfa9af167586a18a8a00b0672cc'}
def load_spec(mode):
    if mode not in HASHES:raise ValueError('pure, strict or time')
    raw=(ROOT/'v12_data'/('formal-'+mode)/'protocol.json').read_bytes()
    if sha256(raw).hexdigest()!=HASHES[mode]:raise ValueError('Protocol changed')
    return json.loads(raw)['spec']
@lru_cache(None)
def load(mode):
    return make(load_spec(mode)['matches'][0]['first'])
def choose(v:View,mode='pure')->int:
    if not isinstance(v,View) or not v.actions:raise ValueError('Expected a public nonterminal View')
    with LOCK:return load(mode)(v)
def build():
    from compact.standalone import build as base
    from gpu.sample_fast import build as sample
    from .accelerator import build as roller
    from v11 import posterior,ending,fast11,policy
    base();sample();roller();posterior.build();ending.build();fast11.build();policy.build()
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--build',action='store_true')
    ap.add_argument('--mode',choices=list(HASHES),default='pure')
    ap.add_argument('--seed',type=int,default=728000001)
    args=ap.parse_args()
    if args.build:build()
    s=deal(args.seed)
    while s.winner is None:
        v=View.from_state(s);i=choose(v,args.mode)
        print(v.seat,show(v.hand),v.opp_n,label(v.actions[i]))
        s=s.play(v.actions[i])
    print('赢家',s.winner,'得分',s.scores)
if __name__=='__main__':main()
