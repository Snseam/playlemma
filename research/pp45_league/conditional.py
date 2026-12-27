"""One exact history only: our first single or pair, then a forced enemy pass."""
import ctypes as C
from math import comb
from random import Random
import numpy as np
from challenge.student import H, I, pack
from compact.nine import finish
from compact.policy import Player
from gpu.sample_fast import Check, _library, LOCK
from pp45.engine import PASS, DECK, RANKS, remove
from pp45.player import View
from v11.policy import shortlist
from v12 import deep
from v12.accelerator import Fast
from v14.packed import packed_hands
from .opening import weight, CFG

PHASE = CFG["alt"]["renew"]
BUDGET = PHASE["n"]
REF = 16 * BUDGET


def reached(v):
    if not isinstance(v, View):
        raise ValueError("Only public View allowed")
    if len(v.history) != 2:
        return False
    (seat, lead), passed = v.history
    return (seat == v.seat and lead.kind in ("single", "pair") and passed == (1-seat, PASS)
            and len(v.hand)+len(lead.cards) == 15 and v.opp_n == 15 and v.target is None
            and v.bombs == (0,0))


def support(v):
    if not reached(v):
        raise ValueError("Only the first forced pass after single or pair")
    m = v.history[0][1]
    pool = remove(DECK, v.hand+m.cards)
    stock = [pool.count(r) for r in RANKS]
    caps = [min(n, len(m.cards)-1 if r > m.rank else 3) for r,n in zip(RANKS,stock)]
    return stock, caps


def index(stock, caps):
    # Count individual physical allocations, not equally likely rank vectors.
    levels = np.zeros((13,16,5), dtype=np.int64)
    multiplicities = np.ones((13,5), dtype=np.int64)
    totals = np.zeros(16, dtype=np.int64)
    totals[0] = 1
    for r,(n,cap) in enumerate(zip(stock,caps,strict=True)):
        for k in range(cap+1):
            multiplicities[r,k] = comb(n,k)
            levels[r,k:,k] = totals[:16-k]*multiplicities[r,k]
        levels[r] = levels[r].cumsum(axis=1)
        totals = levels[r,:,-1]
    return levels, multiplicities, int(totals[15])


def decode(tree, tickets):
    levels, multiplicities, size = tree
    ticket = np.asarray(tickets, dtype=np.int64)
    if size <= 0 or (ticket < 0).any() or (ticket >= size).any():
        raise ValueError("Ticket outside conditional support")
    left = np.full(len(ticket), 15, np.int64)
    out = np.zeros(len(ticket), np.int64)
    for r in reversed(range(13)):
        branch = (ticket[:,None] >= levels[r,left]).sum(axis=1)
        offset = np.where(branch, levels[r,left,branch-1], 0)
        ticket = (ticket-offset)//multiplicities[r,branch]
        left -= branch
        out += branch << (3*r)
    if left.any() or ticket.any():
        raise ValueError("Decode failed")
    return out.view(np.uint64)


def stratified(v, n=BUDGET):
    tree = index(*support(v))
    size = tree[2]
    rng = Random("pp45-l3-strat:" + repr((v.hand,v.opp_n,v.history,v.seat)))
    tickets = [(i*size + rng.randrange(size))//n for i in range(n)]
    return decode(tree, tickets)


def reference(v):
    # Independent random stream, unmodified physical DP of deep, 16x sample count.
    stock, caps = support(v)
    seed = Random("pp45-l3-reference:" + repr((v.hand,v.opp_n,v.history,v.seat))).getstate()[1]
    out = np.empty(REF, dtype=np.uint64)
    with LOCK:
        n = _library().sample_native((I*13)(*stock), (I*13)(*caps), 15, REF,
                         (Check*0)(), 0, (C.c_uint32*625)(*seed), out.ctypes.data_as(C.POINTER(H)))
    if n != REF:
        raise ValueError("Incomplete reference")
    return out


class Conditional:
    def __init__(self):
        self.root = Player(weight("root","sha256"))
        self.roller = Fast()
        self.params = (C.c_float*27265).from_buffer_copy(weight("roller","roller_sha").read_bytes())

    def evaluate(self, v, method):
        if not reached(v):
            raise ValueError("Specialized history required")
        f = finish(v, True)
        if f is not None or len(v.actions) == 1:
            return dict(action=0 if f is None else f, rollouts=0)
        q = self.root.infer(v, (), 0)[0]
        ids = shortlist(v, q, PHASE["top"], PHASE["cut"], 0)
        if len(ids) == 1:
            return dict(action=ids[0], rollouts=0)
        if method == "iid":
            h = packed_hands(v, BUDGET)
        elif method == "strat":
            h = stratified(v)
        elif method == "reference":
            h = reference(v)
        else:
            raise ValueError(method)
        n = REF if method == "reference" else BUDGET
        if h is None or len(h) != n:
            raise ValueError("Incomplete sample")
        # opp_n is still 15. deep applies no history-likelihood reweighting.
        lib = self.roller.lib
        _,hand,pool,target,info,actions = self.roller._args(v,ids)
        mat = np.empty((2,len(ids),n), np.int32)
        if not lib.fast11_init(self.params, len(self.params)) or not lib.fast11_evaluate(
                hand,pool,v.opp_n,target,info,actions,len(ids),h.ctypes.data_as(C.POINTER(H)),n,
                *(a.ctypes.data_as(C.POINTER(I)) for a in mat)):
            raise ValueError("Invalid rollout")
        net, signs = mat.sum(axis=2).tolist()
        values = [(p+PHASE["bonus"]*s)/n + PHASE["prior"]*q[i]
                  for i,p,s in zip(ids,net,signs,strict=True)]
        action = ids[max(range(len(ids)), key=lambda j:(values[j],q[ids[j]]))]
        return dict(ids=ids, action=action, values=values, net=net, signs=signs, rollouts=n*len(ids))

    def __call__(self, v):
        return self.evaluate(v,"strat")["action"] if reached(v) else deep.choose(v)
