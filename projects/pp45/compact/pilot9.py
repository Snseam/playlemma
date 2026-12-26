"""Calibration options for the second, disjoint compute trial."""
from .nine import decide

def even(v):return decide(v,worlds=44,top=3,prior=6,bonus=1)
def narrow(v):return decide(v,worlds=42,early=62,stage=14,cut=.15,top=5,prior=8)
def wide(v):return decide(v,worlds=38,top=4,prior=7,bonus=1)
def extra(v):return decide(v,worlds=44,top=5,prior=7,bonus=1,stage=12,cut=.21)
