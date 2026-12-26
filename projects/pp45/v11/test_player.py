import json,unittest
import numpy as np
from .player import choose,ROOT
from .filter import Posterior
from pp45.engine import deal
from pp45.player import View

class OfflinePlayer(unittest.TestCase):
    def test_only_public_view(self):
        with self.assertRaises(ValueError):choose(deal(664001001))
        with self.assertRaises(ValueError):choose(None)

    def test_weights(self):
        plan=json.loads((ROOT/'v11_data/selected/player.json').read_text())
        net=Posterior(ROOT/plan['filter'],plan['filter_sha'])
        with np.load(ROOT/'v11_data/filter2/fixture.npz',allow_pickle=False) as z:
            np.testing.assert_allclose(net.logits(z['x']),z['p'],rtol=0,atol=1e-5)
        with self.assertRaises(ValueError):Posterior(ROOT/plan['filter'],'incorrect')

    def test_public_actions(self):
        from compact.standalone import choose as v9
        counts=[0,0]
        with (ROOT/'v11_data/cuda/games.jsonl').open() as f:
            for _ in range(24):
                for g in json.loads(next(f)):
                    state=deal(g['seed'])
                    for action in g['steps']:
                        v=View.from_state(state)
                        if v.seat==g['seat']:
                            self.assertEqual(choose(v),action)
                            if len(v.actions)>1:
                                counts[v.opp_n<=6]+=1
                                if v.opp_n>6:self.assertEqual(v9(v),action)
                        state=state.play(v.actions[action])
                    self.assertEqual(state.winner,g['winner'])
        self.assertTrue(all(counts),counts)

if __name__=='__main__':unittest.main()
