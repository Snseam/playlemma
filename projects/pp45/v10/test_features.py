"""Public-only semantics, history order, native batch parity and timing."""
from collections import Counter
from dataclasses import replace
from random import Random
from time import perf_counter
import unittest
import numpy as np
from pp45.engine import State,DECK,PASS,RANKS,deal,remove
from pp45.player import View
from pp45.belief import sample_hands
from .features import encode,encode_many,build,RANK_FEATURES


def positions(n=100):
    out=[]
    for seed in range(191410001,191410401):
        s=deal(seed);rng=Random(seed+191)
        while s.winner is None:
            out.append((s,View.from_state(s)))
            if len(out)>=n:return out
            # Prefer small legal plays for broad history length coverage.
            options=list(s.actions());short=[m for m in options if len(m.cards)<=2]
            s=s.play(rng.choice(short or options))
    raise RuntimeError('Could not construct corpus')


class FeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.corpus=positions(160)

    def test_shapes_finite_and_conservation(self):
        self.assertEqual(len(RANK_FEATURES),16)
        for _,v in self.corpus:
            r,h,g,a=encode(v)
            self.assertEqual([x.shape for x in (r,h,g,a)],[(13,16),(min(len(v.history),32),64),(32,),(len(v.actions),128)])
            for z in (r,h,g,a):
                self.assertEqual(z.dtype,np.float32)
                self.assertTrue(z.flags.c_contiguous)
                self.assertTrue(np.isfinite(z).all())
            cap=np.array([4]*10+[3,1,1])/4
            np.testing.assert_array_equal(r[:,0],cap)
            np.testing.assert_array_equal(r[:,3]+r[:,4]+r[:,5]+r[:,6],r[:,0])
            np.testing.assert_allclose(r[:,1],np.arange(13)/12,atol=4e-8)
            np.testing.assert_allclose(g[0:2],[len(v.hand)/15,v.opp_n/15],atol=4e-8)
            self.assertEqual(g[5],v.target is None)

    def test_independent_action_and_rank_counts(self):
        for _,v in self.corpus[::3]:
            r,h,g,a=encode(v)
            hand=Counter(v.hand);unseen=Counter(remove(DECK,v.hand+tuple(c for _,m in v.history for c in m.cards)))
            own=Counter(c for p,m in v.history if p==v.seat for c in m.cards)
            other=Counter(c for p,m in v.history if p!=v.seat for c in m.cards)
            for j,z in [(3,hand),(4,unseen),(5,own),(6,other)]:
                np.testing.assert_array_equal(r[:,j],[z[k]/4 for k in RANKS])
            for i,m in enumerate(v.actions):
                cards=Counter(m.cards);rest=Counter(remove(v.hand,m.cards))
                np.testing.assert_array_equal(a[i,:13],[cards[k]/4 for k in RANKS])
                np.testing.assert_array_equal(a[i,13:26],[rest[k]/4 for k in RANKS])
                self.assertAlmostEqual(a[i,74],len(m.cards)/15,places=6)
                self.assertEqual(a[i,78],m.cards==v.hand)

    def test_history_oldest_first_and_truncation(self):
        longest=max(self.corpus,key=lambda z:len(z[1].history))[1]
        self.assertGreater(len(longest.history),32)
        for _,v in self.corpus:
            r,h,g,a=encode(v)
            rows=v.history[-32:]
            self.assertEqual(len(h),len(rows))
            for j,(p,m) in enumerate(rows):
                self.assertEqual(h[j,0],p==v.seat)
                self.assertEqual(h[j,1],p!=v.seat)
                self.assertEqual(h[j,2],m==PASS)
                self.assertAlmostEqual(h[j,3],(len(v.history)-len(rows)+j)/60,places=6)
                self.assertAlmostEqual(h[j,63],(len(rows)-1-j)/60,places=6)
                np.testing.assert_array_equal(h[j,30:43],[m.cards.count(k)/4 for k in RANKS])
            if not rows:self.assertEqual(h.shape,(0,64))

    def test_relative_seat_invariance(self):
        for _,v in self.corpus[::4]:
            other=replace(v,seat=1-v.seat,history=tuple((1-p,m) for p,m in v.history))
            for a,b in zip(encode(v),encode(other),strict=True):np.testing.assert_array_equal(a,b)

    def test_true_hidden_hand_is_not_an_input(self):
        checked=0
        for s,v in self.corpus[::10]:
            hh=sample_hands(v.hand,v.opp_n,v.history,v.seat,4)
            original=encode(v)
            for hidden in hh:
                hands=(v.hand,hidden) if not v.seat else (hidden,v.hand)
                hypothetical=State(hands,s.turn,s.target,s.bombs,s.history)
                public=View.from_state(hypothetical)
                self.assertEqual(v,public)
                for a,b in zip(original,encode(public),strict=True):np.testing.assert_array_equal(a,b)
                checked+=1
        self.assertGreater(checked,20)

    def test_hard_pass_caps(self):
        passed=0
        for s,v in self.corpus:
            if not any(p!=v.seat and m==PASS for p,m in v.history):continue
            r,_,_,_=encode(v)
            actual=Counter(s.hands[1-v.seat])
            for j,k in enumerate(RANKS):self.assertGreaterEqual(round(float(r[j,8])*4),actual[k])
            for h in sample_hands(v.hand,v.opp_n,v.history,v.seat,5):
                counts=Counter(h)
                for j,k in enumerate(RANKS):self.assertGreaterEqual(round(float(r[j,8])*4),counts[k])
            passed+=1
        self.assertGreater(passed,10)

    def test_batch_and_index_order(self):
        views=[v for _,v in self.corpus[::5]]
        ids=[tuple(reversed(range(min(7,len(v.actions)))))*2 for v in views]
        batched=encode_many(views,ids)
        self.assertEqual(encode_many([]),[])
        for v,ix,actual in zip(views,ids,batched,strict=True):
            expected=encode(v,ix);full=encode(v)
            for a,b in zip(actual,expected,strict=True):np.testing.assert_array_equal(a,b)
            np.testing.assert_array_equal(actual[3],full[3][list(ix)])
            self.assertEqual(encode(v,[])[3].shape,(0,128))
        with self.assertRaises(ValueError):encode_many(views,[])
        with self.assertRaises(ValueError):encode(views[0],[-1])
        with self.assertRaises(ValueError):encode(deal(1))

    def test_public_k_is_canonical(self):
        # Native rules can retain an ambiguous body length in incomplete planes.
        # Public Python Move contains only cards/kind/rank, so native k must not
        # alter offline versus online features.
        import ctypes as C
        from .features import _prepare,_lib
        from pp45.engine import parse
        views=[v for _,v in self.corpus[::9]]
        views.append(View.from_state(State((parse('333444555666'),parse('7788')))))
        for v in views:
            expected=encode(v)
            data,out,arrays,keep=_prepare(v,None)
            data.target.k=99
            for i in range(data.history_n):data.history[i].k=99
            for i in range(data.action_n):data.actions[i].k=99
            self.assertEqual(_lib().v10_encode(C.byref(data),C.byref(out)),0)
            for a,b in zip(arrays,expected,strict=True):np.testing.assert_array_equal(a,b)

    def test_banked_bombs(self):
        observed=0
        for s,v in positions(1200):
            _,_,g,_=encode(v)
            self.assertAlmostEqual(g[29],v.bombs[0]/3,places=6)
            self.assertAlmostEqual(g[30],v.bombs[1]/3,places=6)
            observed+=any(s.bombs)
        self.assertGreater(observed,0)


if __name__=='__main__':unittest.main()
