"""Calibration only. Freeze the final matched-compute policy separately."""
from .policy import decide

def p32(v):
    return decide(v,worlds=32,top=3,prior=4,bonus=2,paired=False)

def p24(v):
    return decide(v,worlds=24,top=3,prior=4,bonus=2,paired=False)
