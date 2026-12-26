"""Offline frozen PP45 V11. A decision takes only the mover's public View."""
import argparse
from functools import lru_cache
from hashlib import sha256
import json
from threading import RLock
from pp45.engine import deal,show
from pp45.player import View,label
from .policy import ROOT,make

CONFIG_SHA='3b62b7809ec422f7619cf9e03c9b58f19d01dbca5467ebd78e3e3fb5e6a3148c'
LOCK=RLock()

@lru_cache(maxsize=1)
def load():
    raw=(ROOT/'v11_data/selected/player.json').read_bytes()
    if sha256(raw).hexdigest()!=CONFIG_SHA:raise ValueError('Frozen V11 config differs')
    return make(json.loads(raw))

def choose(view:View)->int:
    if not isinstance(view,View) or not view.actions:
        raise ValueError('Expected a nonterminal PP45 View')
    with LOCK:return load()(view)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--build',action='store_true')
    ap.add_argument('--seed',type=int,default=664001001)
    ap.add_argument('--seat',type=int,choices=(0,1),default=0)
    a=ap.parse_args()
    if a.build:
        from compact.standalone import build
        from gpu.sample_fast import build as sample
        from .posterior import build as posterior
        build();sample();posterior()
    from compact.standalone import choose as v9
    from compact.quick import fast
    fast();load()
    state=deal(a.seed)
    while state.winner is None:
        v=View.from_state(state)
        ours=v.seat==a.seat
        i=choose(v) if ours else v9(v)
        print('V11' if ours else 'V9','座位',v.seat,'手牌',show(v.hand),'对方余牌',v.opp_n,'选择',label(v.actions[i]))
        state=state.play(v.actions[i])
    print('胜者',state.winner,'V11 净分',state.scores[a.seat])

if __name__=='__main__':main()
