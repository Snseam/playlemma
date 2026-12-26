import os,unittest
from pp45.engine import deal
from pp45.player import View
from compact.policy import Player
from .bulk import Bulk,ROOT,build
from .test_rollouts import corpus,reference
from .league import BatchPlayer,NativeRollouts,play_batch
from . import sample_fast

class BulkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cpu=os.getenv('PP45_TEST_CUDA')!='1'
        if not (ROOT/'cache'/('bulk-cpu.so' if cls.cpu else 'bulk.so')).exists():build(cls.cpu)
        cls.runner=Bulk(cpu=cls.cpu,chunk_size=137)

    def test_outputs(self):
        model,jobs,_=corpus(53,16,4)
        self.assertEqual(self.runner.evaluate(jobs),reference(model,jobs))
        self.assertEqual(self.runner.evaluate([]),[])
        v,ids,hh=jobs[0]
        self.assertEqual(self.runner.evaluate([(v,ids,())]),[{i:([],[]) for i in ids}])
        with self.assertRaises(ValueError):self.runner.evaluate([(v,(ids[0],ids[0]),hh)])
        with self.assertRaises(ValueError):self.runner.evaluate([(v,(ids[0],),((0,),))])

    def test_root_scores(self):
        if self.cpu:self.skipTest('needs T4')
        model=Player(ROOT.parent/'compact_data/v8-6.bin')
        views=[View.from_state(deal(220101000+i)) for i in range(240)]
        views+=[v for v,_,_ in corpus(116,8,5)[1]]
        scores=self.runner.roots(views)
        expected=[model.infer(v)[0] for v in views]
        self.assertEqual(len(scores),len(expected))
        self.assertEqual([len(x) for x in scores],[len(x) for x in expected])
        delta=max(abs(p-q) for a,b in zip(scores,expected) for p,q in zip(a,b))
        print('root parity',len(views),sum(map(len,scores)),delta,flush=True)
        self.assertEqual(expected,scores)

    def test_full_games(self):
        if not (ROOT/'cache/sample_fast.so').exists():sample_fast.build()
        cfg={'worlds':12}
        a=BatchPlayer(cfg=cfg,runner=self.runner,sampler=sample_fast.sample_hands,root_batch=None if self.cpu else self.runner.roots)
        ref=BatchPlayer(cfg=cfg,runner=NativeRollouts())
        seeds=range(220101400,220101414)
        rows,t=play_batch(seeds,a,'K8',reference=ref)
        self.assertEqual(rows,play_batch(seeds,ref,'K8')[0])
        self.assertGreater(t['parity_choices'],20)

if __name__=='__main__':unittest.main()
