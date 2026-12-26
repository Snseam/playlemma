import json
from math import isfinite
from pathlib import Path
import unittest
from unittest.mock import patch

from pp45.engine import PASS, State, deal, legal, parse
from pp45.player import View
from pp45.belief import sample_hands
from pp45.endings import bomb_case
from phase2.opponent import (
    BASE, MODEL_FILE, NAMES, _history_log_likelihood, _split, features,
    load_model, loss, model_document, posterior_weights, probabilities,
)


class OpponentTests(unittest.TestCase):
    def test_fitted_model_and_probability_schema(self):
        weights=load_model()
        self.assertEqual(len(weights),len(NAMES))
        self.assertTrue(any(abs(w)>.01 for w in weights))
        s=deal(86001)
        moves,probs=probabilities(s.hands[s.turn],15,None)
        self.assertEqual(moves,s.actions())
        self.assertAlmostEqual(sum(probs),1)
        self.assertTrue(all(isfinite(x) and x>0 for x in probs))
        self.assertTrue(all(len(features(s.hands[s.turn],15,None,a))==len(NAMES) for a in moves))

    def test_forced_move_is_one(self):
        moves,probs=probabilities(parse("3"),1,next(m for m in legal(parse("4"),2) if m.kind=="single"))
        self.assertEqual(moves,(PASS,))
        self.assertEqual(probs,(1.0,))

    def test_unknown_current_world_cannot_change_posterior(self):
        original=bomb_case()
        alt=State((original.hands[0],parse("3")),original.turn,original.target,
                  original.bombs,original.history)
        v=View.from_state(original)
        h=sample_hands(v.hand,v.opp_n,v.history,v.seat)
        a=posterior_weights(v,h)
        b=posterior_weights(View.from_state(alt),h)
        self.assertEqual(a,b)
        self.assertAlmostEqual(sum(a),1)
        self.assertTrue(all(x>0 for x in a))
        for i,x in enumerate(h):
            for j,y in enumerate(h):
                if x==y:self.assertEqual(a[i],a[j])

    def test_invalid_world_zero_and_valid_world_normalized(self):
        s=bomb_case()
        v=View.from_state(s)
        # 7 is unavailable since the actual mover already has four copies.
        h=(parse("7"),parse("A"),parse("2"))
        weights=posterior_weights(v,h)
        self.assertEqual(weights[0],0)
        self.assertAlmostEqual(sum(weights),1)
        self.assertEqual(posterior_weights(v,()),())
        self.assertEqual(posterior_weights(v,(parse("7"),)),(0.0,))

    def test_uninformative_prior_is_equal_before_any_action(self):
        s=deal(86603)
        view=View.from_state(s)
        hands=sample_hands(view.hand,15,(),view.seat,limit=24)
        probs=posterior_weights(view,hands)
        self.assertTrue(all(abs(p-1/24)<1e-12 for p in probs))

    def test_past_voluntary_choices_change_candidate_likelihood(self):
        state=State((parse("346"),parse("557A")),turn=1)
        pair=next(m for m in state.actions() if m.kind=="pair")
        state=state.play(pair).play(PASS)
        seven=next(m for m in state.actions() if m.cards==parse("7"))
        state=state.play(seven)
        view=View.from_state(state)
        # Same observed 55 then 7, possible last 7/8/A yield different legal alternatives.
        h=tuple(parse(s) for s in ("7","8","A"))
        p=posterior_weights(view,h)
        self.assertAlmostEqual(sum(p),1)
        self.assertGreater(max(p)-min(p),.001)
        self.assertTrue(all(isfinite(_history_log_likelihood(view,c,load_model())) for c in h))

    def test_metrics_use_held_out_deals_and_fit_beats_uniform(self):
        d=json.loads((BASE/"phase2_data"/"opponent_metrics.json").read_text())
        self.assertGreater(d["metrics"]["test"]["n"],100)
        self.assertLess(d["metrics"]["test"]["nll"],d["metrics"]["test"]["uniform_nll"])
        self.assertGreater(d["metrics"]["test"]["top1"],.25)
        self.assertGreater(d["belief"]["n"],10)
        self.assertTrue(all(_split(r["seed"])=="test" for r in d["belief"]["positions"]))
        seeds=[r["seed"] for r in d["belief"]["positions"]]
        self.assertEqual(len(seeds),len(set(seeds)))
        self.assertTrue(all(r["samples"]>=8 for r in d["belief"]["positions"]))


if __name__=="__main__":
    unittest.main()
