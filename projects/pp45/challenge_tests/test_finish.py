import unittest
from challenge.finish import compare,example,guaranteed_bomb
from pp45.engine import State,parse,legal
from pp45.player import View


class FinishTests(unittest.TestCase):
    def test_three_kings_limit(self):
        s=example()
        self.assertEqual(s.actions()[guaranteed_bomb(View.from_state(s))].kind,"bomb")
        row=compare(s)
        self.assertEqual((row["v7_score"],row["fix_score"]),(30,40))

    def test_possible_higher_bomb_blocks_override(self):
        h=parse("JJJJ66")
        v=View(h,7,0,None,(0,0),(),legal(h,7))
        self.assertIsNone(guaranteed_bomb(v))
        v=View(h,3,0,None,(0,0),(),legal(h,3))
        self.assertIsNotNone(guaranteed_bomb(v))

    def test_no_override_if_wings_cannot_finish(self):
        for hand in ("59QQQQ","QQQQ","234QQQQ"):
            h=parse(hand)
            v=View(h,8,0,None,(0,0),(),legal(h,8))
            self.assertIsNone(guaranteed_bomb(v))
