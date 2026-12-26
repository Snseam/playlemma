import unittest
from .compact import *
from .ending import worlds,solve
from side_v13.endgame import prefix,ranges,public_root
from collections import defaultdict
from pp45.engine import parse
class TestResponse(unittest.TestCase):
    def test_marginal(self):
        hist=prefix(746000003)
        piles=defaultdict(Counter)
        for hands,n in ranges(hist):piles[hands[0]][hands[1]]+=n
        for own,expected in list(piles.items())[::13]:
            s=public_root(hist,(own,next(iter(expected))))
            v=View.from_state(s)
            found=dict(worlds(v))
            self.assertEqual(set(expected),set(found))
            for h,w in expected.items():self.assertEqual(w*sum(found.values()),found[h]*sum(expected.values()))
    def test_example(self):
        hist=prefix(746000053)
        side=1-hist[-1][0];hand=parse('4K')
        hands=next(h for h,_ in ranges(hist) if h[side]==hand)
        v=View.from_state(public_root(hist,hands))
        z=solve(v,deep.choose,lambda v,h:np.ones(len(h)))
        # Fixed own physical cards condition away the 3 x 3 choices of our 4 and K.
        joint=sum(n for h,n in ranges(hist) if h[side]==hand)
        self.assertEqual(joint,6210)
        self.assertEqual(z['mass']*9,joint)
        self.assertEqual(z['choice'],1)
        np.testing.assert_allclose(z['net'],[1.4434782608695653,2.2579710144927536],atol=1e-10)
    def test_private(self):
        hist=prefix(746000003);sides=defaultdict(list)
        for h,w in ranges(hist):
            sides[h[0]].append(h)
            if len(sides[h[0]])>1 and len(public_root(hist,h).actions())>1:break
        s,t=[public_root(hist,h) for h in sides[h[0]][:2]]
        self.assertNotEqual(s.hands,t.hands)
        self.assertEqual(View.from_state(s),View.from_state(t))
        f=Specialist()
        self.assertRaises(ValueError,f,s)
        self.assertEqual(f(View.from_state(s)),f(View.from_state(t)))
if __name__=='__main__':unittest.main()
