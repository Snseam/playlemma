import unittest,json
from .player import choose,load_spec
from .search import make
from .policy import make as original
from .contest import ROOT,deal,View
from v11.player import choose as v11
from gpu.sample_fast import sample_hands
from pp45.belief import sample_hands as reference
class Tests(unittest.TestCase):
    def test_optional_counter(self):
        from .verify import same_play
        a=dict(games=[{'steps':[1]}],counts=[dict(rollouts=102,searches=1)])
        self.assertTrue(same_play(a,dict(a,counts=[dict(a['counts'][0],exact=0)])))
        self.assertFalse(same_play(a,dict(a,counts=[dict(a['counts'][0],exact=1)])))
        self.assertFalse(same_play(a,dict(a,games=[{'steps':[0]}])))
    def test_public_only(self):
        with self.assertRaises(ValueError):choose(deal(728000003))
        with self.assertRaises(ValueError):choose(View.from_state(deal(728000003)),'invalid')
    def test_v11(self):
        f=make(dict(model='V11',mode='time'))
        n=0
        for seed in range(728000001,728000031):
            s=deal(seed)
            while s.winner is None:
                v=View.from_state(s)
                a=f(v);self.assertEqual(a,v11(v))
                if len(v.actions)>1:
                    args=(v.hand,v.opp_n,v.history,v.seat,48)
                    self.assertEqual(sample_hands(*args),reference(*args))
                    n+=1
                s=s.play(v.actions[a])
        self.assertGreater(n,100)
    def test_counts(self):
        v=View.from_state(deal(728000012))
        for mode in ['pure','strict','time']:
            c=load_spec(mode)['matches'][0]['first']
            f=make(c);self.assertEqual(f(v),choose(v,mode))
            if mode=='time':
                # The .21 cutoff can drop the third action on an opening.
                self.assertIn(f.counts['rollouts'],(0,68,102))
            else:self.assertEqual(f.counts['rollouts'],240 if mode=='strict' else 0)
    def test_roller(self):
        from . import accelerator
        import ctypes as C
        c=load_spec('strict')['matches'][0]['first']
        f=make(c)
        b=(ROOT/'compact_data/small-5.bin').read_bytes()
        params=(C.c_float*27265).from_buffer_copy(b)
        count=0
        for seed in range(728000031,728000061):
            v=View.from_state(deal(seed))
            i=f(v)
            self.assertEqual(accelerator.library().fast11_init(params,len(params)),1)
            if original(c)(v)!=i:count+=1
            self.assertEqual(f(v),i)
        self.assertGreater(count,0)
if __name__=='__main__':unittest.main()
