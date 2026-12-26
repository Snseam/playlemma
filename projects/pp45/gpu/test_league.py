"""Run local tests with unittest or use --cuda for real CUDA decision parity."""
from dataclasses import replace
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pp45.engine import State,deal
from pp45.player import View
from pp45.belief import sample_hands
from compact.quick import decide
from compact.contest import pair
from .league import BatchPlayer,NativeRollouts,Game,play_batch,DEFAULT,BASE


class LeagueTests(unittest.TestCase):
    def actor(self,cfg=None,runner=None):
        return BatchPlayer(cfg=cfg,runner=runner or NativeRollouts())

    def test_reference_matches_v9_settings(self):
        for cfg in [{},{'worlds':8,'top':5,'cut':0.,'extra':False},
                    {'worlds':12,'top':5,'stage':4,'cut':.15,'early':16}, {'worlds':0}]:
            actor=self.actor(cfg)
            views=[]
            for seed in range(210010071,210010076):
                s=deal(seed)
                for _ in range(6):
                    if s.winner is not None:break
                    views.append(View.from_state(s))
                    s=s.play(s.actions()[0])
            expected=[decide(v,**actor.cfg) for v in views]
            self.assertEqual(actor.choose(views),expected)

    def test_full_swapped_games_equal_old_arena(self):
        actor=self.actor()
        rows,times=play_batch(range(210010001,210010004),actor,'K8')
        cfg=dict(opponent='K8',search=dict(DEFAULT))
        expected=[pair((seed,cfg)) for seed in range(210010001,210010004)]
        self.assertEqual(rows,expected)
        self.assertEqual(len(rows),3)
        self.assertGreater(times['opponent_choices'],0)
        self.assertGreater(actor.timing['hypothetical_rollouts'],0)

    def test_hidden_cards_do_not_change_the_player_view(self):
        s=deal(210010001);v=View.from_state(s)
        samples=sample_hands(v.hand,v.opp_n,v.history,v.seat,3)
        views=[]
        for hand in samples:
            hands=(v.hand,hand) if v.seat==0 else (hand,v.hand)
            t=State(hands,v.seat)
            self.assertEqual(v,View.from_state(t))
            views.append(View.from_state(t))
        self.assertEqual(len(set(self.actor().choose(views))),1)

    def test_self_play_uses_gpu_actor_for_both_players(self):
        rows,t=play_batch([210010005],self.actor({'worlds':4}),'V9')
        self.assertEqual(t['opponent_choices'],0)
        a,b=rows[0]
        self.assertEqual(a['steps'],b['steps'])
        self.assertEqual(a['score'],-b['score'])

    def test_bad_rollout_output_is_rejected(self):
        class Bad:
            def evaluate(self,batches):return [{} for _ in batches]
        actor=self.actor({'worlds':4,'cut':0.,'top':3},runner=Bad())
        with self.assertRaisesRegex(ValueError,'candidate set'):
            actor.choose([View.from_state(deal(210010004))])

    def test_empty_batch_and_invalid_opponent(self):
        self.assertEqual(self.actor().choose([]),[])
        g=Game(210010001,0)
        with self.assertRaisesRegex(ValueError,'illegal index'):g.play(-1)
        with self.assertRaisesRegex(ValueError,'Unfinished'):g.record()

    def test_cuda_or_portable_kernel_matches_moves_and_games(self):
        from .rollouts import ROOT,Rollouts
        cuda=os.environ.get('PP45_TEST_CUDA')=='1'
        file=ROOT/'cache'/('rollouts.so' if cuda else 'rollouts-cpu.so')
        if not file.exists():self.skipTest('Compile CUDA or portable rollouts first')
        cfg=dict(worlds=4,top=3,cut=0.)
        actual=BatchPlayer(cfg=cfg,runner=Rollouts(library=file))
        reference=self.actor(cfg)
        a,t=play_batch([210010141,210010142],actual,'K8',reference=reference)
        b,_=play_batch([210010141,210010142],reference,'K8')
        self.assertEqual(a,b)
        self.assertGreater(t['parity_choices'],10)


if __name__=='__main__':
    import sys
    if '--cuda' in sys.argv:
        os.environ['PP45_TEST_CUDA']='1'
        sys.argv.remove('--cuda')
    unittest.main()
