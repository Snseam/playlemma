"""Compare against saved dev6 actions, then time on untouched public decisions."""
import sys, json
from . import clock6
from .packed import Packed, packed_hands, pack
from .inputs import D, sample_hands, sha, BASE

def run():
    held = json.loads((D/'heldtime.json').read_text())
    player = Packed(**held['cfg'])
    saved = {(s['seed'],s['ply']):s for s in held['samples']}
    count = 0
    for row in clock6.corpus(held['seed'],100,0)['positions']:
        v = clock6.decode(row['view'])
        if v.opp_n>3:
            n = 576 if not v.history or v.opp_n<=6 else 544
            ref = sample_hands(v.hand,v.opp_n,v.history,v.seat,n)
            assert list(map(pack,ref))==list(packed_hands(v,n))
            count += len(ref)
        assert player(v)==saved.pop((row['seed'],row['ply']))['v14'][2]
    assert not saved
    result = dict(samples=count,decisions=len(held['samples']),input=sha(D/'heldtime.json'),
                  source=sha(BASE/'v14/packed.py'))
    print(result,flush=True)
    clock6.write(D/'packed-check.json',result)
    clock6.Agent = Packed
    sys.argv = ['packed',json.dumps(held['cfg']),'808000001','100','packedtime']
    clock6.main()
if __name__=='__main__':run()
