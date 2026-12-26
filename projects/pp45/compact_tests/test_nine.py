from collections import Counter
from dataclasses import replace
import hashlib
import json
import sys
import unittest
from pp45.engine import deal, PASS, State, parse
from pp45.player import View
from pp45.belief import sample_hands
from challenge_tests.test_inference import position,continuation
from compact import quick
from compact.policy import network
from compact.generate import OUT, ROOT
from compact.lock9 import choose,strict,only_net,PRIMARY,STRICT
from compact.nine import finish


class TestNine(unittest.TestCase):
    def test_promoted_weights(self):
        for tag in ['train','small']:
            data=json.loads((OUT/(tag+'.json')).read_text())
            row=data['selected']
            self.assertEqual(row,min(data['curve'],key=lambda r:r['regret']))
            self.assertEqual(hashlib.sha256((OUT/row['file']).read_bytes()).hexdigest(),row['sha256'])

    def test_hidden_hand_independence(self):
        for seed in [101,2001,31,205,44]:
            v=View.from_state(deal(seed))
            hands=sample_hands(v.hand,15,(),v.seat,3)
            outputs=[choose(View.from_state(position(v,h))) for h in hands]
            self.assertEqual(len(set(outputs)),1)
            self.assertEqual(v,View.from_state(position(v,hands[0])))

    def test_native_referee(self):
        count=0
        model=quick.fast()
        for seed in range(6200,6208):
            s=deal(seed)
            while s.winner is None:
                v=View.from_state(s)
                if len(v.actions)>1:
                    hh=sample_hands(v.hand,v.opp_n,v.history,v.seat,3)[:3]
                    _,rows,_=model.infer(v,hh,3)
                    for i,(pts,w) in rows.items():
                        for h,p,win in zip(hh,pts,w,strict=True):
                            self.assertEqual((p,win),continuation(model,position(v,h),i))
                            count+=1
                s=s.play(v.actions[only_net(v)])
        self.assertGreater(count,150)

    def test_two_sizes_and_numpy(self):
        try:import numpy as np
        except ImportError:self.skipTest('NumPy required for independent dense check')
        from compact.small import restore as small
        from challenge.refine import restore as big
        from challenge.fit import forward
        for m,file,load in [(quick.fast(),'small-5.bin',small),(network('v8-6.bin'),'v8-6.bin',big)]:
            params=load(OUT/file)
            for seed in range(400,415):
                v=View.from_state(deal(seed))
                q,_,x=m.infer(v,features=True)
                scores=forward(np.array(x).reshape(-1,384),params)[-1].ravel()
                np.testing.assert_allclose(scores,q,atol=2e-6,rtol=3e-6)

    def test_bomb_premium(self):
        from challenge.finish import example
        s=example();v=View.from_state(s)
        direct=s.play(v.actions[strict(v)])
        self.assertEqual(direct.scores[v.seat],30)
        s=s.play(v.actions[choose(v)])
        self.assertEqual(s.actions(),(PASS,))
        s=s.play(PASS)
        v2=View.from_state(s)
        self.assertEqual(s.play(v2.actions[choose(v2)]).scores[v.seat],40)

    def test_no_bomb_guarantee(self):
        v=View.from_state(State((parse('663333'),parse('44445'))))
        self.assertNotEqual(v.actions[finish(v,True)].kind,'bomb')

    def test_strict_protocol(self):
        self.assertEqual((STRICT['worlds'],STRICT['top'],STRICT['cut'],STRICT['extra']),(8,5,0,False))
        from unittest.mock import patch
        for seed in range(931,937):
            v=View.from_state(deal(seed))
            with patch.object(quick,'sample_hands',wraps=sample_hands) as draw:
                strict(v)
                draw.assert_called_once_with(v.hand,15,(),v.seat,8)
            with patch.object(quick,'sample_hands',side_effect=AssertionError):
                i=only_net(v)
                q=network('v8-6.bin').infer(v)[0]
                self.assertEqual(i,max(range(len(q)),key=q.__getitem__))

    def test_calibration_parity(self):
        d=json.loads((OUT/'preflight9.json').read_text())
        self.assertGreater(d['rollouts'],8000)
        for key in ['small_top1_diff','small_rollout_diff','kuapao_trajectory_or_choice_diff']:
            self.assertEqual(d[key],0)

    def test_timing_reconstruction(self):
        clock=json.loads((ROOT.parent/'compute_data/timing-v9-final.json').read_text())
        self.assertEqual(Counter(tuple(r['stratum']) for r in clock['rows']).most_common()[-1][1],200)
        self.assertEqual(len({r['seed'] for r in clock['rows']}),1200)
        self.assertEqual(sum(r['results']['K8']['action']!=r['results']['K8fast']['action'] for r in clock['rows']),0)
        self.assertEqual(Counter(r['order'][0] for r in clock['rows']),Counter(V9=400,K8=400,K8fast=400))
        from compute.timing import metric
        for policy in ['V9','K8','K8fast']:
            for key in ['thread_cpu_ms','wall_ms']:
                raw=[r['results'][policy][key] for r in clock['rows']]
                self.assertEqual(metric(raw,20.),clock['summary'][policy]['overall'][key])
