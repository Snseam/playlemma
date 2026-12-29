from functools import lru_cache
from projects.guandan.cards import Move

KINDS = ('pass','single','pair','triple','house','straight','pairs','triples','bomb','flush','kings')
@lru_cache(maxsize=8192)
def encode(m):
    if len(m.cards)>10:
        raise ValueError('too many cards')
    return bytes((KINDS.index(m.kind),m.rank,m.pair,len(m.cards),*m.cards)).ljust(14,b'\x00')

def decode(b):
    k,r,p,n=b[:4]
    return Move(KINDS[k],tuple(b[4:4+n]),r,p)
