from .quick import decide
def test(v):return decide(v,worlds=34,top=3,prior=6,bonus=1,cut=.21)
def other(v):return decide(v,worlds=31,top=3,prior=7,bonus=1)
