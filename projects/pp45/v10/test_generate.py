"""Native shard generation and public-history/scorer/memmap contract tests."""
import json
from pathlib import Path
import tempfile
import unittest
from pp45.engine import DECK,PASS,RANKS,Move,State,legal,remove
from pp45.player import View
from pp45.belief import sample_hands
from challenge.student import information
from .generate import generate,validate,array_layout,DEFAULT_ROOT
TYPES=('single','pair','bomb','straight','pairs','triple','plane','four','pass')
def hand(code):return tuple(r for j,r in enumerate(RANKS) for _ in range((code>>(3*j))&7))
def move(data):
    code,kind,rank,n,k=data
    if kind==8:return PASS
    m=Move(TYPES[kind],hand(code),RANKS[rank])
    if len(m.cards)!=n:raise ValueError('Incorrect move length')
    return m

def view(row):
    history=tuple((p,move(a)) for p,a in row['history']);target=move(row['target'])
    return View(hand(row['hand']),row['enemy'],row['seat'],None if target==PASS else target,(0,0),history,tuple(move(a) for a in row['actions']))

class GenerationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory(prefix='pp45-v10-generate-');cls.path=Path(cls.temp.name)/'data'
        cls.report=generate(cls.path,seed=318760001,shards=2,deals=16,workers=2)
    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()
    def test_layout_counts_and_sources(self):
        self.assertEqual(len(self.report['shards']),2);self.assertGreater(self.report['groups'],100)
        for name in ('shard-00000','shard-00001'):
            meta=validate(self.path/name);self.assertEqual(meta['arrays'],array_layout(meta))
            for k in ('forced_passes','root_decisions','explored_decisions'):self.assertGreater(meta[k],0)
            self.assertEqual(meta['q_order'],['kuapao','v9_root']);self.assertEqual(meta['arrays']['q.bin']['dtype'],'<f4');self.assertEqual(meta['arrays']['sizes.bin']['dtype'],'<i4')
    def test_candidates_and_public_history_replay(self):
        passes=0
        for folder in self.path.glob('shard-*'):
            for raw in (folder/'audit.jsonl').read_text().splitlines():
                row=json.loads(raw);v=view(row)
                self.assertEqual(tuple(information(v)),tuple(row['pass16']))
                self.assertEqual(hand(row['unseen']),remove(DECK,v.hand+tuple(c for _,m in v.history for c in m.cards)))
                self.assertEqual(len(set(v.actions)),len(v.actions));self.assertTrue(all(a in legal(v.hand,v.opp_n,v.target) for a in v.actions));self.assertTrue(2<=len(v.actions)<=24)
                hidden=sample_hands(v.hand,v.opp_n,v.history,v.seat,2);self.assertTrue(hidden)
                for h in hidden:
                    initial=[(),()]
                    initial[v.seat]=tuple(sorted(v.hand+tuple(c for p,m in v.history if p==v.seat for c in m.cards)))
                    initial[1-v.seat]=tuple(sorted(h+tuple(c for p,m in v.history if p!=v.seat for c in m.cards)))
                    self.assertEqual(tuple(map(len,initial)),(15,15));s=State(tuple(initial),v.history[0][0] if v.history else v.seat)
                    for p,m in v.history:self.assertEqual(p,s.turn);s=s.play(m);passes+=m==PASS
                    self.assertEqual((s.hands[v.seat],len(s.hands[1-v.seat]),s.turn,s.target),(v.hand,v.opp_n,v.seat,v.target))
        self.assertGreater(passes,0)
    def test_byte_reproducibility_and_resume(self):
        again=Path(self.temp.name)/'same';generate(again,seed=318760001,shards=2,deals=16,workers=1)
        for p in self.path.glob('shard-*/*.bin'):self.assertEqual(p.read_bytes(),(again/p.parent.name/p.name).read_bytes())
        before=(self.path/'shard-00000/q.bin').read_bytes();generate(self.path,seed=318760001,shards=2,deals=16,workers=1)
        self.assertEqual(before,(self.path/'shard-00000/q.bin').read_bytes())
        with self.assertRaises(ValueError):generate(self.path,seed=318760002,shards=2,deals=16,workers=1)
    def test_truncated_array_and_wrong_teacher_rejected(self):
        p=self.path/'shard-00000/q.bin';raw=p.read_bytes()
        try:
            p.write_bytes(raw[:-4])
            with self.assertRaises(ValueError):validate(p.parent)
        finally:p.write_bytes(raw)
        fake=Path(self.temp.name)/'fake.bin';fake.write_bytes(bytes(140417*4))
        from .generate import teacher_file
        with self.assertRaises(ValueError):teacher_file(fake)

class NumericGenerationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:import numpy as np
        except ImportError:raise unittest.SkipTest('NumPy numeric reference requires training Python')
        cls.np=np;cls.temp=tempfile.TemporaryDirectory(prefix='pp45-v10-numeric-');cls.path=Path(cls.temp.name)/'data';generate(cls.path,318770001,shards=1,deals=12,workers=1)
    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()
    def test_memmap_labels_features_match_public_python_reference(self):
        from .features import encode
        from challenge.match import native
        from compact.policy import Player
        root=Player(DEFAULT_ROOT);np=self.np;folder=self.path/'shard-00000';meta=validate(folder)
        data={n:np.memmap(folder/n,mode='r',dtype=s['dtype'],shape=tuple(s['shape'])) for n,s in meta['arrays'].items()}
        sizes=data['sizes.bin'];aa=np.concatenate(([0],np.cumsum(sizes[:,1])));hh=np.concatenate(([0],np.cumsum(sizes[:,0])))
        for raw in (folder/'audit.jsonl').read_text().splitlines():
            row=json.loads(raw);i=row['group'];v=view(row);rank,hist,glob,actions=encode(v)
            np.testing.assert_array_equal(data['ranks.bin'][i],rank);np.testing.assert_array_equal(data['global.bin'][i],glob)
            np.testing.assert_array_equal(data['hist.bin'][hh[i]:hh[i+1]],hist);np.testing.assert_array_equal(data['actions.bin'][aa[i]:aa[i+1]],actions)
            q=data['q.bin'][aa[i]:aa[i+1]]
            np.testing.assert_allclose(q[:,0],native(v,(),True)[0],rtol=1e-6,atol=1e-7)
            np.testing.assert_allclose(q[:,1],root.infer(v,(),len(v.actions))[0],rtol=1e-5,atol=1e-6)
            np.testing.assert_array_equal(q,np.array(row['q'],dtype='f'))
        self.assertEqual(aa[-1],meta['rows']);self.assertEqual(hh[-1],meta['events']);self.assertTrue(all(np.isfinite(x).all() for x in data.values()))
