"""Independent mathematical and privacy checks for V10."""
from dataclasses import replace
import json
from pathlib import Path
from random import Random
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from projects.guandan.game import deal
from research.guandan.v9.ensemble import Player as Frozen
from research.guandan.v9.policy import decode
from research.guandan.v10.build import BASE, ROOT, BENCH, CACHE, PARENTS, digest, sources
from research.guandan.v10.policy import Player

def dense(x,weights,i,n,activation=True):
    j=i+x.shape[1]*n
    result=x@weights[i:j].reshape(-1,n)+weights[j:j+n]
    if activation:result=result/(1+np.exp(-result))
    return result,j+n

def normalize(x):
    y=np.exp(x-x.max(axis=1,keepdims=True))
    return y/y.sum(axis=1,keepdims=True)

def forward(x,weights):
    a,i=dense(x,weights,0,144)
    b,i=dense(a,weights,i,96)
    c,i=dense(b,weights,i,28,False)
    belief=np.hstack([normalize(z) for z in np.split(c,[8,16,24],axis=1)])
    d,i=dense(np.hstack([b,belief]),weights,i,64)
    z,i=dense(d,weights,i,10,False)
    if i!=len(weights):raise ValueError('bad parameter layout')
    return np.hstack([belief,normalize(z[:,6:]),normalize(z[:,:6])])

def runtime_files():
    files=[ROOT/'projects/guandan'/p for p in ('cards.py','game.py')]
    files+=[BASE.parent/'v9'/p for p in ('build.py','policy.py')]
    files+=[(BASE/k).resolve() for k in sources('player')]
    files+=[BASE/p for p in ('build.py','policy.py')]
    files+=[BENCH/'settings.json',*PARENTS,BENCH/'one/network.bin',BENCH/'two/network.bin']
    return files

class TestPlayer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.player=Player()

    def test_isolation(self):
        with TemporaryDirectory(dir=CACHE) as tmp:
            for file in runtime_files():
                target=Path(tmp)/file.relative_to(ROOT)
                target.parent.mkdir(exist_ok=True,parents=True)
                shutil.copyfile(file,target)
            script="""
import sys,os
sys.path.insert(0,os.getcwd())
class Block:
    def find_spec(self,name,*args):
        if name.split('.')[0] in ('numpy','torch','engines','benchmarks') or name.endswith(('.search','.train','.generate')):
            raise RuntimeError(name)
sys.meta_path.insert(0,Block())
from research.guandan.v10.policy import Player
from projects.guandan.game import deal
p=Player()
t=deal(101610001,9)
while t.turn is not None:
    t=t.play(p(t.observe()))
print('standalone',len(t.history),t.order)
"""
            subprocess.run([sys.executable,'-B','-I','-c',script],cwd=tmp,check=True)

    def test_private_and_legal(self):
        rng=Random(101620001)
        old=Frozen()
        steps=permutations=changed=ranked=0
        for i in range(39):
            t=deal(101620001+i,2+i%13)
            while t.turn is not None:
                obs=t.observe()
                j,buf,n=self.player.rank(obs)
                pick=self.player(obs)
                moves=[decode(buf[q*176:q*176+14]) for q in range(n)]
                self.assertEqual(moves[j],obs.moves[pick])
                self.assertTrue(set(moves)<=set(obs.moves))
                oj,prior,score=old.rank(obs)
                self.assertEqual(moves,[decode(prior[14*q:14*q+14]) for q in range(len(score))])
                if n>1:
                    ranked+=1
                    baseline=[row['baseline'] for row in self.player.inspect(obs)['candidates']]
                    np.testing.assert_allclose(baseline,score,atol=2e-6)
                    changed+=oj!=j
                if len(obs.order)<2 and len(obs.moves)>1:
                    hands=list(t.hands)
                    rest=[c for seat,h in enumerate(hands) if seat!=obs.seat for c in h]
                    rng.shuffle(rest)
                    for seat,h in enumerate(hands):
                        if seat!=obs.seat:
                            hands[seat]=tuple(sorted(rest[:len(h)]))
                            del rest[:len(h)]
                    alt=replace(t,hands=tuple(hands)).observe()
                    self.assertEqual(obs,alt)
                    self.assertEqual((j,buf,n),self.player.rank(alt))
                    permutations+=1
                steps+=1
                t=t.play(rng.randrange(len(obs.moves)) if i%3==1 else pick)
        self.assertGreater(changed,0)
        print('actions',steps,'permutations',permutations,'reranked',ranked,'changes',changed)

    def test_predictions(self):
        x=[];prob=[]
        for i in range(13):
            t=deal(101630001+i,2+i)
            while t.turn is not None:
                obs=t.observe()
                inp=np.zeros((8,432),'f')
                j,buf,n=self.player.rank(obs,inp.ctypes.data)
                if n>1:
                    x.extend(inp[:n])
                    for k in range(n):
                        prob.append(np.frombuffer(buf,offset=176*k+24,count=38,dtype='<f4'))
                t=t.play(obs.moves.index(decode(buf[j*176:j*176+14])))
        expected=np.mean([forward(np.stack(x),np.fromfile(BENCH/name/'network.bin','<f4'))
                          for name in ('one','two')],axis=0)
        actual=np.stack(prob)
        np.testing.assert_allclose(expected,actual,atol=2e-5)
        for joint in np.split(actual,[8,16,24,28,32],axis=1):
            np.testing.assert_allclose(joint.sum(1),1.,atol=1.e-6)
        print('forecast rows',len(x),'max abs error',abs(actual-expected).max())

    def test_inputs(self):
        obs=deal(101640001).observe()
        for other in (replace(obs,resisted=True),replace(obs,tribute=(None,))):
            with self.assertRaises(ValueError):
                self.player(other)
        with self.assertRaises(ValueError):Player([float('nan')]*4)

    def test_lineage(self):
        a,b=(json.loads((BENCH/name/'plan.json').read_text()) for name in ('one','two'))
        self.assertLessEqual(a['train']['seed']+a['train']['deals'],b['train']['seed'])
        self.assertLessEqual(b['train']['seed']+b['train']['deals'],b['valid']['seed'])
        self.assertEqual(a['valid'],b['valid'])
        for name,plan in zip(('one','two'),(a,b)):
            for d in (plan['train'],plan['valid']):
                self.assertEqual(d['sources'],sources('collect'))
                self.assertEqual(d['generator'],digest(BASE/'generate.py'))
                self.assertEqual(d['builder'],digest(BASE/'build.py'))
                for file,h in d['weights'].items():self.assertEqual(digest(ROOT/file),h)
            self.assertEqual(plan['trainer'],digest(BASE/'train.py'))
            self.assertEqual(plan['encoder'],sources('extract'))
            self.assertEqual(plan['loader'],digest(BASE/'data.py'))
            path=BENCH/name
            record=json.loads((path/'selected.json').read_text())
            log=[json.loads(l) for l in (path/'log.jsonl').read_text().splitlines()]
            self.assertEqual(record,min(log,key=lambda r:r['selection_loss']))
            self.assertEqual(record['weights'],digest(path/'network.bin'))

if __name__=='__main__':
    unittest.main()
