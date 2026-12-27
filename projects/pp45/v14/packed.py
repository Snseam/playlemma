"""dev6 deployment variant. Keep samples in their native 39-bit format."""
import ctypes as C
from collections import Counter
from random import Random
from gpu.sample_fast import _library, Check, LOCK as SAMPLER_LOCK
from pp45.engine import DECK, PASS, RANKS, remove
from challenge.student import pack, convert, H, I
from v11 import posterior
from .focused import Focus, LOCK, View, finish, shortlist, np


def packed_hands(v, n):
    # Same physical draws and constraints as gpu.sample_fast.sample_hands.
    stock = Counter(remove(DECK, v.hand + tuple(c for _, m in v.history for c in m.cards)))
    caps = stock.copy()
    tests, later, ours = [], (), len(v.hand)
    for i in reversed(range(len(v.history))):
        actor, move = v.history[i]
        if actor == v.seat:
            ours += len(move.cards)
        elif move == PASS:
            target = v.history[i-1][1]
            for r in RANKS:
                if target.kind == 'bomb' and r <= target.rank:
                    continue
                bound = len(target.cards)-1 if r > target.rank and target.kind in ('single','pair') else 3
                caps[r] = min(caps[r], bound-later.count(r))
            if target.kind not in ('single','pair','bomb'):
                tests.append(Check(pack(later), ours, convert(target)))
        else:
            if ours == 1 and move.kind == 'single':
                if later and max(later)>move.rank:
                    return None
                for r in RANKS:
                    if r>move.rank:
                        caps[r] = min(caps[r], 0)
            later += move.cards
    if min(caps.values())<0 or sum(caps.values())<v.opp_n:
        return None
    seed = Random(repr((v.hand, v.opp_n, v.history, v.seat))).getstate()[1]
    out = np.empty(n, dtype=np.uint64)
    with SAMPLER_LOCK:
        count = _library().sample_native((I*13)(*(stock[r] for r in RANKS)),
            (I*13)(*(caps[r] for r in RANKS)), v.opp_n, n, (Check*len(tests))(*tests), len(tests),
            (C.c_uint32*625)(*seed), out.ctypes.data_as(C.POINTER(H)))
    if count<0:
        raise ArithmeticError('invalid public sample')
    return out[:count]


class Packed(Focus):
    def __call__(self, v):
        if not isinstance(v, View) or not v.actions:
            raise ValueError('public view required')
        if v.opp_n<=3 or self.limit!=3 or self.early or not self.stop:
            return super().__call__(v)
        if len(v.actions)==1:
            return 0
        k = finish(v, True)
        if k is not None:
            return k
        with LOCK:
            q = self.root.infer(v, (), 0)[0]
            ids = shortlist(v, q, 6, .205, 0)
            if len(ids)==1:
                return ids[0]
            late = v.opp_n<=6
            h = packed_hands(v, 576 if not v.history or late else 544)
            if h is None or not len(h):
                return ids[0]
            ptr = C.POINTER(H)
            w = np.ones(len(h))
            if v.opp_n<15:
                x = np.empty((len(h),128),dtype=np.float32)
                who, moves = posterior._history(v.history)
                found = posterior._library().posterior_features(pack(v.hand),v.opp_n,v.seat,
                    who,moves,len(v.history),h.ctypes.data_as(ptr),len(h),
                    x.ctypes.data_as(C.POINTER(C.c_float)))
                if found!=len(h):
                    raise ValueError('inconsistent history')
                z = self.old.logits(x)
                u = np.exp((.88 if late else .8)*(z-z.max()))
                w = ((1.-.12)*u/u.mean()+.12).astype(float)
            base = np.asarray(q)[ids]*(6. if not v.history else 2. if late else 4.5)
            bonus = 2. if v.history else 1.8
            lib = self.roller.lib
            if not lib.fast11_init(self.buf.ctypes.data_as(C.POINTER(C.c_float)),len(self.buf)):
                raise ValueError('roller')
            _,hand,pool,target,info,actions = self.roller._args(v,ids)
            def run(hh):
                self.counts['rollouts'] += len(hh)*len(ids)
                mat = np.empty((2,len(ids),len(hh)), dtype=np.int32)
                if not lib.fast11_evaluate(hand,pool,v.opp_n,target,info,actions,len(ids),
                    hh.ctypes.data_as(ptr),len(hh),*(a.ctypes.data_as(C.POINTER(I)) for a in mat)):
                    raise ArithmeticError('incomplete rollout')
                return mat[0]+bonus*mat[1]
            n = self.stop
            a = run(h[:n])
            if n<len(h):
                u = w[:n]
                z = a@u/u.sum()+base
                k = int(z.argmax())
                std = ((a[k]-a)*u).std(1)*np.sqrt(n*(1-n/len(h)))/u.sum()
                if all(i==k or z[k]-z[i]>self.guard*std[i]+.04 for i in range(len(ids))):
                    self.counts['stop'] += 1
                    return ids[k]
                a = np.column_stack([a,run(h[n:])])
            return ids[int((a@w/w.sum()+base).argmax())]
