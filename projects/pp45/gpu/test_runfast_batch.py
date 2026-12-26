"""The decoder and report tests run without PyTorch. Torch/CUDA checks are gated."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pp45.engine import State,parse,legal
from pp45.player import View
from gpu.runfast_batch import (BatchedRunFast,NativeReference,decode,encode,frozen_blob,
                               generate_views,parity,timing)

HAS_TORCH=importlib.util.find_spec('torch') is not None


class BatchCoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.native=NativeReference()
        cls.views,cls.corpus=generate_views(120,126000001)

    def test_frozen_export_rejects_altered_weights(self):
        raw,meta=frozen_blob()
        self.assertEqual(len(raw),165684*4)
        self.assertEqual(meta['step'],110000128)
        with tempfile.TemporaryDirectory() as folder:
            altered=bytearray(raw);altered[20]^=1
            (Path(folder)/'weights.bin').write_bytes(altered)
            with patch('gpu.runfast_batch.CACHE',Path(folder)):
                with self.assertRaises(ValueError):frozen_blob()

    def test_decoding_reuses_original_info_and_selected_action(self):
        for v in self.views:
            expected=self.native.decide(v)
            outputs=self.native.forward(encode(v))
            self.assertEqual(decode(v,outputs),expected)
            self.assertEqual(decode(v,outputs,False),self.native.decide(v,False))
        h=parse('3')
        forced=View(h,5,0,None,(0,0),(),legal(h,5))
        self.assertEqual(decode(forced,None),self.native.decide(forced))

    def test_seed_corpus_is_reproducible_and_public_only(self):
        other,meta=generate_views(120,126000001)
        self.assertEqual(other,self.views)
        self.assertEqual(meta,self.corpus)
        self.assertTrue(all(len(v.actions)>1 for v in other))
        self.assertFalse(any(hasattr(v,'hands') for v in other))
        with self.assertRaises(ValueError):generate_views(0,1)

    def test_report_counts_exact_actions_and_detects_numeric_error(self):
        native=self.native
        class Same:
            def score_observations(self,rows):return [native.forward(x) for x in rows]
        result=parity(Same(),native,self.views,17)
        self.assertTrue(result['passed'])
        self.assertEqual(result['exact_actions'],len(self.views))
        self.assertEqual(result['maximum_absolute_error'],dict(main=0.,kicker=0.,value=0.))
        class Altered:
            def score_observations(self,rows):
                out=[native.forward(x) for x in rows]
                return [(a,k,v+1000) for a,k,v in out]
        result=parity(Altered(),native,self.views[:4],3)
        self.assertFalse(result['passed'])
        self.assertEqual(result['values_outside_tolerance'],4)
        self.assertEqual(result['action_mismatches'],0)

    def test_action_mismatch_is_a_failed_report(self):
        native=self.native
        class Altered:
            def score_observations(self,rows):
                out=[native.forward(x) for x in rows]
                return [([-x for x in a],k,v) for a,k,v in out]
        result=parity(Altered(),native,self.views,19)
        self.assertFalse(result['passed'])
        self.assertGreater(result['action_mismatches'],0)
        self.assertTrue(result['first_mismatches'])

    def test_timing_repeats_and_warmup_are_counted(self):
        calls=[];sync=[]
        r=timing(lambda:calls.append(1),30,warmup=2,repeats=3,synchronize=lambda:sync.append(1))
        self.assertEqual(len(calls),5)
        self.assertEqual(len(sync),7)
        self.assertGreater(r['states_per_second'],0)
        self.assertEqual(r['states'],30)


@unittest.skipUnless(HAS_TORCH,'PyTorch is unavailable on this local machine')
class TorchBatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        torch.set_num_threads(1)
        cls.model=BatchedRunFast('cpu')
        cls.native=NativeReference()
        cls.views,_=generate_views(97,126100001)

    def test_cpu_fp32_three_heads_and_actions_match_native(self):
        result=parity(self.model,self.native,self.views,23)
        self.assertTrue(result['passed'],result)
        expected=[self.native.decide(v) for v in self.views]
        self.assertEqual(self.model.decide_many(self.views),expected)
        self.assertEqual(self.model.choose_many(self.views),[i for i,_ in expected])
        self.assertEqual(self.model.choose_many([]),[])
        self.assertEqual(self.model.score_observations([]),[])

    def test_fp32_tensor_contract(self):
        torch=self.model.torch
        for x in (torch.zeros(4,79),torch.zeros(4,80,dtype=torch.float64)):
            with self.assertRaises(ValueError):self.model.score_tensor(x)
        out=self.model.score_tensor(torch.zeros(3,80,dtype=torch.float32))
        self.assertEqual([tuple(t.shape) for t in out],[(3,294),(3,13),(3,1)])
        self.assertTrue(all(t.dtype==torch.float32 and not t.requires_grad for t in out))

    def test_cuda_fp32_parity_if_available(self):
        import torch
        if not torch.cuda.is_available():self.skipTest('CUDA is unavailable')
        model=BatchedRunFast('cuda')
        result=parity(model,self.native,self.views,31)
        self.assertTrue(result['passed'],result)
        self.assertEqual(model.choose_many(self.views),[self.native.choose(v) for v in self.views])
