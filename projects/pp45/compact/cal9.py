from .quick import decide
def w36(v):return decide(v,worlds=36,top=3,prior=7,bonus=1,cut=.17)
def s36(v):return decide(v,worlds=36,top=5,prior=7,bonus=1,cut=.17,stage=9)
def w34(v):return decide(v,worlds=34,top=4,prior=7,bonus=1,cut=.11)
