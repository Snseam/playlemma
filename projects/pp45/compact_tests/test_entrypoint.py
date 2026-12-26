import unittest
from pp45.engine import deal
from pp45.player import View
from compact import standalone,lock9

class ExportTests(unittest.TestCase):
    def test_production_export(self):
        self.assertEqual(standalone.SETTINGS,lock9.PRIMARY)
        for seed in [131173008,131173013,132497001,132497047]:
            s=deal(seed)
            while s.winner is None:
                v=View.from_state(s)
                i=standalone.choose(v)
                self.assertEqual(i,lock9.choose(v))
                s=s.play(v.actions[i])

    def test_full_game_is_not_a_view(self):
        with self.assertRaises(ValueError):standalone.choose(deal(100))
