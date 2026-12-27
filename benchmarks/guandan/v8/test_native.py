"""Cross-check the learning environment against the independent Python referee."""
import ctypes as c
from dataclasses import replace
from pathlib import Path
from random import Random
import unittest

import numpy as np

from projects.guandan.cards import DECK, legal
from projects.guandan.game import deal, State
from research.guandan.v8.native import Actor, decode, buffer, model, PARAMS, library
from research.guandan.v8.inference import build, integer, ptr
from research.guandan.v8.search import Search

HERE=Path(__file__).resolve().parent
WEIGHTS=HERE/'a1/actor-2000.bin'

class Referee(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib=build('audit.cpp')
        cls.lib.trace.argtypes=[ptr,c.c_uint64,integer,c.c_bool,ptr,ptr,ptr,ptr]
        cls.lib.one_possible.argtypes=[ptr,integer,integer]
        cls.weights=model(WEIGHTS)

    def test_trace(self):
        total=0
        for seed in range(1,261):
            level=2+(seed-1)%13
            deck=(c.c_ubyte*108)()
            turns=(c.c_ubyte*440)()
            order=(c.c_ubyte*4)()
            path=c.create_string_buffer(440*14)
            n=self.lib.trace(buffer(self.weights),88410000+seed,level,seed%2==0,
                             deck,turns,order,path)
            self.assertCountEqual(DECK,deck)
            self.assertTrue(3<=n<440)
            h=tuple(tuple(sorted(deck[27*i:27*i+27])) for i in range(4))
            state=State(h,turns[0],level,(level,level))
            for k in range(n):
                self.assertEqual(turns[k],state.turn)
                m=decode(path[14*k:14*k+14])
                state=state.play(state.actions().index(m))
            self.assertIsNone(state.turn)
            self.assertEqual(tuple(order),state.order)
            total+=n
        print('native trajectories',260,'decisions',total)

    def test_candidates(self):
        player=Actor(WEIGHTS)
        nodes=entries=0
        for index in range(52):
            state=deal(88420001+index,2+index%13)
            rng=Random(index+1)
            while state.turn is not None:
                obs=state.observe()
                chosen=player.rank(obs)
                legal_set=set(obs.moves)
                proposed=[decode(player.output[14*i:14*i+14]) for i in range(player.count.value)]
                self.assertTrue(set(proposed)<=legal_set)
                self.assertEqual(any(len(m.cards)==len(obs.hand) for m in obs.moves),
                                 any(len(m.cards)==len(obs.hand) for m in proposed))
                nodes+=1;entries+=len(proposed)
                state=state.play(obs.moves.index(proposed[chosen]) if index%2 else rng.randrange(len(obs.moves)))
        print('observations',nodes,'representatives checked',entries)

    def test_finish(self):
        rng=Random(88430001)
        for i in range(6500):
            n=1+i%10
            l=2+i%13
            hand=tuple(sorted(rng.sample(DECK,n)))
            self.assertEqual(bool(self.lib.one_possible(bytes(hand),n,l)),
                             any(len(m.cards)==n for m in legal(hand,l)),(hand,l))

    def test_learning(self):
        x=np.zeros(PARAMS,'f')
        grad=np.zeros_like(x)
        stats=np.zeros(2)
        def update():
            library().selfplay(buffer(x),88440001,32,.88,buffer(grad),buffer(stats))
            return grad.copy(),stats.copy()
        g,a=update()
        h,b=update()
        self.assertTrue(np.isfinite(g).all())
        self.assertGreater(np.linalg.norm(g),0)
        np.testing.assert_array_equal(g,h)
        np.testing.assert_array_equal(a,b)

    def test_value_model(self):
        weights=np.fromfile(HERE/'a1/return.bin','<f4')
        x=np.random.default_rng(88460001).normal(0,.3,(150,160)).astype('f')
        y=x.copy()
        cursor=0
        for dim,width in ((160,96),(96,64),(64,6)):
            end=cursor+dim*width
            y=y@weights[cursor:end].reshape(dim,width)+weights[end:end+width]
            cursor=end+width
            if width!=6:
                y=y/(1+np.exp(-y))
        self.assertEqual(len(weights),cursor)
        y=np.exp(y-y.max(axis=1,keepdims=True))
        y/=y.sum(axis=1,keepdims=True)
        lib=build("search.cpp")
        lib.predict.argtypes=[ptr,ptr,ptr]
        lib.predict.restype=c.c_float
        out=np.empty_like(y)
        for features,probs in zip(x,out):
            q=lib.predict(buffer(weights),buffer(features),buffer(probs))
            self.assertAlmostEqual(q,float(probs@[-4,-3,-2,2,3,4]),places=5)
        np.testing.assert_allclose(y,out,atol=4.e-6)

    def test_dark_cards(self):
        rng=Random(88450001)
        fast=Actor(WEIGHTS)
        deep=Search(WEIGHTS,6,broad=True,critic=True)
        checks=0
        for i in range(13):
            t=deal(88450001+i,2+i)
            while t.turn is not None:
                obs=t.observe()
                choice=fast(obs)
                if len(obs.moves)>1 and len(obs.order)<2:
                    hands=list(t.hands)
                    unseen=[c for s,h in enumerate(hands) if s!=t.turn for c in h]
                    rng.shuffle(unseen)
                    for s,h in enumerate(hands):
                        if s!=t.turn:
                            hands[s]=tuple(sorted(unseen[:len(h)]))
                            del unseen[:len(h)]
                    other=replace(t,hands=tuple(hands)).observe()
                    self.assertEqual(obs,other)
                    self.assertEqual(choice,fast(other))
                    self.assertEqual(deep(obs),deep(other))
                    checks+=1
                t=t.play(choice)
        print('hidden hand permutations',checks)
        self.assertGreater(deep.changed,0)

if __name__=='__main__':
    unittest.main()
