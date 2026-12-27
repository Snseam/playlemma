"""V8.3 prototype. Override a delayed finish only with a common losing allocation."""
from benchmarks.doudizhu.v8 import ceiling, play
from research.doudizhu.trump_witness import forced_finish


def guard(v):
    if (v.landlord is not None and v.target is None and len(v.actions)>1
            and sum(v.counts)-len(v.hand)<=12 and any(m.cards==v.hand for m in v.actions)
            and ceiling.constraints(v)[1]=="defer"):
        return forced_finish(v)


class Policy(ceiling.Policy):
    def choose(self,v,cropped=False):
        i = None if cropped else guard(v)
        if i is None:
            return super().choose(v,cropped)
        self.actor.review = None
        self.actor.changed = False
        self.reason = "counterexample"
        return self.actor.choose(v,(i,))


class AuctionPolicy(Policy):
    def __init__(self):
        self.actor = play.AuctionActor()


if __name__ == "__main__":
    from unittest.mock import patch
    from benchmarks.doudizhu import v7_play
    with patch.dict(v7_play.REASONS, {"handoff":"队友能整手翻倍走完","defer":"仍可能翻倍，保留原网络选择",
                                     "counterexample":"暗牌存在强制反杀，立即走完保胜"}):
        v7_play.main(Policy,AuctionPolicy,__doc__)
