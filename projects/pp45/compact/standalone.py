"""Public-view V9 interface and local compiler. No opponent checkpoint needed."""
from argparse import ArgumentParser
from functools import lru_cache
from hashlib import sha256
from threading import RLock
from pp45.engine import deal,show
from pp45.player import View,label
from .generate import CACHE,OUT,ROOT
from .quick import decide
from .accelerate import build as compile_cpp
from .build9 import fast as compile_quick

WEIGHTS={
    "v8-6.bin":"cf2234283c513bd4fa18b71ee6df2d83fd9f82f330846a2127ce89d1da9f63a1",
    "small-5.bin":"7ed04df6ae849e28214c922231b9108a7cd7989935344b4b1911ce5f9dc541a5"
}
SETTINGS=dict(worlds=34,top=3,prior=6.,bonus=1.,cut=.21,extra=True)
_mutex=RLock()


def build():
    CACHE.mkdir(exist_ok=True)
    compile_cpp(ROOT.parent/"challenge"/"student.cpp","player")
    compile_quick()


@lru_cache(maxsize=1)
def check_weights():
    for f,d in WEIGHTS.items():
        if sha256((OUT/f).read_bytes()).hexdigest()!=d:raise ValueError("Weight mismatch "+f)
    for name in ["player.so","quick.so"]:
        if not (CACHE/name).is_file():raise RuntimeError("Run python3 -B -m compact.standalone --build first")


def choose(view:View)->int:
    """Return an index into view.actions. Serialize access to native caches."""
    if not isinstance(view,View) or not view.actions:raise ValueError("Need a nonterminal PP45 View")
    with _mutex:
        check_weights()
        return decide(view,**SETTINGS)


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--build",action="store_true",help="Compile before loading the player")
    ap.add_argument("--seed",type=int,default=131173008)
    ap.add_argument("--play",action="store_true",help="Complete a deterministic local self-play game")
    a=ap.parse_args()
    if a.build:build()
    s=deal(a.seed)
    while s.winner is None:
        v=View.from_state(s)
        i=choose(v)
        print("座位",v.seat,"手牌",show(v.hand),"对方余牌",v.opp_n,"选择",i,label(v.actions[i]))
        if not a.play:return
        s=s.play(v.actions[i])
    print("胜者",s.winner,"净分",s.scores)


if __name__=="__main__":main()
