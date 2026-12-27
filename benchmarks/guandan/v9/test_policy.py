"""Test deterministic GD108 inference without importing a teacher or an opponent."""
import ctypes as ct
from dataclasses import replace
from math import comb
from pathlib import Path
from random import Random
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from projects.guandan.game import deal
from research.guandan.v9.build import BASE, CACHE, ROOT
from research.guandan.v9.policy import Student, decode
from research.guandan.v9.ensemble import Player

class PolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.player=Player()

    def test_legal_and_private(self):
        rng=Random(91450001)
        different=choices=total=permutations=0
        for i in range(39):
            state=deal(91450001+i,2+i%13)
            while state.turn is not None:
                obs=state.observe()
                ix,buf,scores=self.player.rank(obs)
                options=[decode(buf[k*14:k*14+14]) for k in range(len(scores))]
                self.assertTrue(set(options)<=set(obs.moves))
                self.assertEqual(ix,scores.index(max(scores)))
                action=obs.moves.index(options[ix])
                self.assertEqual(self.player(obs),action)
                total+=1
                if len(scores)>1:
                    choices+=1
                    different+=ix!=0
                if len(obs.moves)>1 and len(obs.order)<2:
                    hands=list(state.hands)
                    pool=[c for s,h in enumerate(hands) if s!=obs.seat for c in h]
                    rng.shuffle(pool)
                    for s,h in enumerate(hands):
                        if s!=obs.seat:
                            hands[s]=tuple(sorted(pool[:len(h)]))
                            del pool[:len(h)]
                    altered=replace(state,hands=tuple(hands)).observe()
                    self.assertEqual(obs,altered)
                    self.assertEqual(self.player.rank(altered),(ix,buf,scores))
                    permutations+=1
                state=state.play(rng.randrange(len(obs.moves)) if i%3==0 else action)
        print('legal trace decisions',total,'ranked groups',choices,'non-prior choices',different,
              'hidden permutations',permutations)
        self.assertGreater(different,10)

    def test_forward(self):
        # Check all trained dense layers, prior combination and candidate choice
        # on legal decisions with a separate NumPy implementation.
        f=np.frombuffer(self.player.first.params,'<f4')
        g=np.frombuffer(self.player.second.params,'<f4')
        np.testing.assert_array_equal(f[:1104+22054],g[:1104+22054])
        np.testing.assert_array_equal(f[-5:],g[-5:])
        layers=[]
        for data in (f,g):
            layers.append(self.read_layers(data))
        self._check_forward(layers,f[-5:])

    def read_layers(self,f):
        before=1104+22054
        layers=[]
        for a,b in ((288,160),(160,96),(96,48),(48,3)):
            end=before+a*b
            layers.append((f[before:end].reshape(a,b),f[end:end+b]))
            before=end+b
        self.assertEqual(len(f),before+5)
        return layers

    def _check_forward(self,networks,weights):
        rng=Random(91460001)
        samples=0
        maxerr=0
        for i in range(13):
            t=deal(91460001+i,2+i)
            while t.turn is not None:
                obs=t.observe()
                x=np.zeros((8,288),'f')
                best,buf,scores=self.player.rank(obs,x.ctypes.data)
                if len(scores)>1:
                    features=x[:len(scores)]
                    raw=features[:,64]*20
                    q=features[:,160]*4
                    predicted=0
                    for layers in networks:
                        y=features
                        for w,b in layers:
                            y=y@w+b
                            if y.shape[1]!=3:y=y/(1+np.exp(-y))
                        cols=np.stack([y[:,0],raw,q,y[:,1]+.12*(raw+10*q),
                                       2/(1+np.exp(-y[:,2]))-1],1)
                        predicted=predicted+(cols@weights)/2
                    maxerr=max(maxerr,float(np.max(abs(predicted-scores))))
                    np.testing.assert_allclose(predicted,scores,atol=7e-5,rtol=2e-5)
                    self.assertLessEqual(predicted.max()-predicted[best],.00007)
                    samples+=len(scores)
                t=t.play(rng.randrange(len(obs.moves)))
        print('forward candidates',samples,'max error',maxerr)

    def test_inputs(self):
        obs=deal(91470001,5).observe()
        with self.assertRaises(ValueError):
            self.player(replace(obs,resisted=True))
        with self.assertRaises(ValueError):
            self.player(replace(obs,tribute=(None,)))
        with self.assertRaises(ValueError):
            Student(b'broken')

    def test_standalone(self):
        # Rebuild in a directory with no simulator .cpp, search source, teacher,
        # belief weights, training set, solver, or third-party opponent.
        runtime=['projects/guandan/'+s for s in ('game.py','cards.py')]
        runtime+=['research/guandan/v8/'+s+'.hpp' for s in ('cards','policy','counter','value','belief')]
        runtime+=['research/guandan/v9/'+s for s in ('ensemble.py','policy.py','build.py','features.hpp',
                                                     'records.hpp','student.cpp')]
        runtime+=['benchmarks/guandan/v9/policy.bin','benchmarks/guandan/v9/s2/net-11.bin']
        with TemporaryDirectory(dir=CACHE) as tmp:
            for name in runtime:
                path=Path(tmp)/name
                path.parent.mkdir(exist_ok=True,parents=True)
                shutil.copyfile(ROOT/name,path)
            script="""
import os,sys
sys.path.insert(0,os.getcwd())
class Forbidden:
    def find_spec(self,name,*_):
        if name.split('.')[0] in ('engines','benchmarks','numpy','torch') or name.endswith(('.search','.train','.generate')):
            raise AssertionError(name)
sys.meta_path.insert(0,Forbidden())
from research.guandan.v9.ensemble import Player
from projects.guandan.game import deal
p=Player()
t=deal(91480001,10)
while t.turn is not None:
    t=t.play(p(t.observe()))
print('isolated CPU forward only',len(t.history),t.order)
"""
            subprocess.run([sys.executable,'-I','-B','-c',script],cwd=tmp,check=True)

    def test_chance(self):
        # Diagnostic wrapper is built only in this temporary test directory.
        with TemporaryDirectory(dir=CACHE) as folder:
            tmp=Path(folder)
            src=tmp/'odds.cpp'
            src.write_text('#include "features.hpp"\nextern "C" float odds(int n,int k,int r,int t){return student::chance(n,k,r,t);}\n')
            binary=tmp/'odds.so'
            subprocess.run(['clang++','-std=c++20','-O2','-I',str(BASE),'-fPIC','-shared',
                            str(src),'-o',str(binary)],check=True)
            f=ct.CDLL(str(binary)).odds
            f.argtypes=[ct.c_int]*4
            f.restype=ct.c_float
            for n in (1,2,3,6,11,23,52,81):
                for k in range(n+1):
                    for r in range(min(n,27)+1):
                        for t in range(1,5 if k<=10 else 2):
                            p=sum(comb(k,j)*comb(n-k,r-j) for j in range(t,min(k,r)+1))/comb(n,r)
                            self.assertAlmostEqual(f(n,k,r,t),p,places=6)

if __name__=='__main__':
    unittest.main()
