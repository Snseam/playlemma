"""V8.5 only skips the win advisor when responding to the opposing team."""
from benchmarks.doudizhu.v8 import ceiling, certified


def context(v):
    if v.target is None:
        return "lead"
    return "partner" if v.allies(v.seat,v.leader) else "opponent"


class AuctionPolicy(certified.AuctionPolicy):
    def choose(self, v, cropped=False):
        # V8.3 certificates apply only on leads. Keep every V8.2 tactical rule.
        if (context(v)=="opponent" and 1<len(v.actions)<=32
                and ceiling.constraints(v,cropped)[1]=="network"):
            self.reason = "network"
            self.actor.review = None
            self.actor.changed = False
            return self.actor.choose(v)
        return super().choose(v,cropped)
