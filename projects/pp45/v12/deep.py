"""Secondary, higher-time PP45 option. Does not detect or inspect the opponent."""
from .player import LOCK,View,ROOT,sha256,json,lru_cache,deal,label,show,build,argparse
from .search import make
HASH='e502cc5a5f2a2ef462189f00d54080b42f9e3640a5b23840db5a579277b9490a'
def spec():
    raw=(ROOT/'v12_data/paired-k48/protocol.json').read_bytes()
    if sha256(raw).hexdigest()!=HASH:raise ValueError('Secondary config changed')
    return json.loads(raw)['spec']
@lru_cache(None)
def load():return make(spec()['matches'][0]['first'])
def choose(v:View)->int:
    if not isinstance(v,View) or not v.actions:raise ValueError('Expected a public View')
    with LOCK:return load()(v)
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--seed',type=int,default=728000001);ap.add_argument('--build',action='store_true')
    args=ap.parse_args()
    if args.build:build()
    s=deal(args.seed)
    while s.winner is None:
        v=View.from_state(s);i=choose(v);print(v.seat,show(v.hand),v.opp_n,label(v.actions[i]))
        s=s.play(v.actions[i])
    print('赢家',s.winner,'得分',s.scores)
