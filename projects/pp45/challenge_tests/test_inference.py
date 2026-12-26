import math
import sys
import unittest
from pp45.engine import State, deal, PASS
from pp45.player import View
from pp45.belief import sample_hands
from challenge.agent import Agent
from challenge.student import OUT, Student


def position(v,hidden):
    hands=(v.hand,hidden) if v.seat==0 else (hidden,v.hand)
    return State(hands,v.seat,v.target,(0,0),v.history)


def continuation(model,s,i):
    seat=s.turn
    s=s.play(s.actions()[i])
    while s.winner is None:
        v=View.from_state(s)
        if len(v.actions)==1:i=0
        elif any(a.cards==v.hand for a in v.actions):
            i=next(i for i,m in enumerate(v.actions) if m.cards==v.hand)
        else:
            q=model.infer(v)[0]
            i=max(range(len(v.actions)),key=q.__getitem__)
        s=s.play(v.actions[i])
    return s.scores[seat],1 if s.winner==seat else -1


def states(model,seed):
    s=deal(seed)
    while s.winner is None:
        v=View.from_state(s)
        if len(v.actions)>1:yield s,v
        s=s.play(v.actions[model.choose(v,worlds=0)])


class TestIndependent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.agent=Agent(OUT/"v6-4.bin")

    def test_cpp_rollout_equals_referee(self):
        n=0
        for seed in range(8200100,8200110):
            for _,v in states(self.agent,seed):
                hh=sample_hands(v.hand,v.opp_n,v.history,v.seat,3)[:3]
                _,rows,_=self.agent.infer(v,hh,3)
                for i,(points,signs) in rows.items():
                    for h,p,w in zip(hh,points,signs,strict=True):
                        self.assertEqual((p,w),continuation(self.agent,position(v,h),i))
                        n+=1
        self.assertGreater(n,250)

    def test_history_likelihood(self):
        # Rebuild the opponent's previous observations independently by
        # replaying each hypothesized initial state with the Python referee.
        count=0
        for seed in range(8200200,8200205):
            for _,v in states(self.agent,seed):
                if len(v.history)<2:continue
                hh=sample_hands(v.hand,v.opp_n,v.history,v.seat,4)
                values=self.agent.logp(v,hh,.052,3)
                for h,raw in zip(hh,values):
                    cards=list(position(v,h).hands)
                    for p,m in v.history:cards[p]=tuple(sorted(cards[p]+m.cards))
                    s=State(tuple(cards),v.history[0][0])
                    events=[]
                    for p,m in v.history:
                        self.assertEqual(p,s.turn)
                        u=View.from_state(s)
                        if p!=v.seat and m!=PASS:
                            q=self.agent.infer(u)[0]
                            chosen=q[u.actions.index(m)]
                            den=sum(math.exp(min(35,(z-chosen)/.052)) for z in q)
                            pr=0 if any(a.cards==u.hand for a in u.actions) else 1/den
                            events.append(math.log(.91*pr+.09/len(q)) if len(q)>1 else 0)
                        s=s.play(m)
                    self.assertAlmostEqual(raw,sum(events[-3:]),places=5)
                    count+=1
        self.assertGreater(count,30)

    def test_view_isolation(self):
        v=View.from_state(deal(8200022))
        hh=sample_hands(v.hand,v.opp_n,v.history,v.seat,4)
        self.assertGreater(len(set(hh)),1)
        models=[self.agent,Student(OUT/"student-8.bin")]
        for m in models:
            expected=m.choose(v,worlds=16)
            for h in hh:
                alt=View.from_state(position(v,h))
                self.assertEqual(alt,v)
                self.assertEqual(m.choose(alt,worlds=16),expected)
        self.assertNotIn("challenge.match",sys.modules)
        self.assertNotIn("challenge.model",sys.modules)

    def test_python_numpy_forward(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("NumPy is used only by the training Python")
        from challenge.refine import restore
        from challenge.fit import forward
        params=restore(OUT/"v6-4.bin")
        for seed in range(8200300,8200306):
            for _,v in states(self.agent,seed):
                pred,_,features=self.agent.infer(v,features=True)
                x=np.ctypeslib.as_array(features).reshape(-1,384)
                np.testing.assert_allclose(pred,forward(x,params)[-1][:,0],rtol=3e-5,atol=3e-6)
