"""Public, per-seat NumPy actor from the HyperDou-Net v1.0 BF16 weights.

Uses DDZ54's legal move list to form the model's 134-token action trie. No
hidden hand is needed to keep time or update a seat's own attention history.
"""
from functools import lru_cache
from io import BytesIO
from zipfile import ZipFile

import numpy as np

from benchmarks.doudizhu.open_weights import checked
from projects.doudizhu.rules import TRUMPS, PASS

KINDS = ("pass", "single", "pair", "triple", "bomb", "rocket", "triple_one",
         "triple_pair", "straight", "pairs", "plane", "plane_one", "plane_pair",
         "four_two", "four_pairs")
WIDTHS = {"straight": 1, "pairs": 2, "plane": 3, "plane_one": 4, "plane_pair": 5}
START = {"single": 0, "pair": 15, "triple": 28, "bomb": 67}
LIMITS = (15, 13, 13, 13, 13, 13, 13, 12, 10, 8)
RANK_SLOTS = 8 * np.arange(8)
GLOBAL_SLOTS = 32 * np.arange(30)
ANGLES = np.outer(np.arange(512, dtype=np.float32),
                  1 / (10000 ** (np.arange(32, dtype=np.float32) / 32)))
COS, SIN = np.cos(ANGLES), np.sin(ANGLES)


@lru_cache(maxsize=8192)
def tokens(m):
    r, kind = m.rank, m.kind
    if kind in START:
        return (r + START[kind],)
    if kind in TRUMPS or kind == "pass":
        return (123 if kind == "pass" else 124,)
    if kind in ("straight", "pairs"):
        s = r + 1 - len(m.cards) // WIDTHS[kind]
        return ((115 if kind == "straight" else 105) + s, 93 + r)
    if kind.startswith("plane"):
        s = r + 1 - len(m.cards) // WIDTHS[kind]
        prefix = (132, 93 + s, 93 + r)
        if kind == "plane":
            return (*prefix, 133)
    else:
        s = r
        prefix = {"triple_one": (41 + r,), "triple_pair": (54 + r,),
                  "four_two": (80 + r,), "four_pairs": (131, 67 + r)}[kind]
    rest = tuple(card for card in m.cards if card < s or card > r)
    if "pair" in kind:
        rest = tuple(15 + card for card in rest[::2])
    return prefix + rest


def observation(v):
    """Rotate the fixed-contract pure-play game so that the landlord is seat 0."""
    role = (v.seat - v.landlord) % 3
    local = np.zeros((15, 8), dtype=np.int32)
    played = [(s, m) for s, m in v.history if m.kind != "bid"]
    bombs = [0, 0, 0]
    pos = 0
    for s, m in played:
        rel = (s - v.seat) % 3
        for r in m.cards:
            local[r, 1 + rel] += 1
        bombs[rel] += m.kind in TRUMPS
        pos += len(tokens(m))
    for column, hand in ((0, v.hand), (4, v.bottom), (6, v.target.cards if v.target else ())):
        for r in hand:
            local[r, column] += 1
    local[:, 7] = 4 - local[:, :4].sum(axis=1)
    local[13:, 7] -= 3
    m = v.target or PASS
    run = len(m.cards) // WIDTHS[m.kind] if m.kind in WIDTHS else int(m != PASS)
    rank = 13 if m.kind == "rocket" else m.rank + 1 - run
    passes = 2 if not v.target else int(played[-1][1] == PASS)
    counts = [v.counts[(v.seat + j) % 3] for j in range(3)]
    glob = np.array([0, 3 if v.target else 2, 0, 0, role, role, 4, 0, 0, 3, 0, 0, 0,
                     1 + min(sum(bombs), 5), *counts, *bombs, min(sum(bombs), 8),
                     KINDS.index(m.kind), rank, run, passes, 15, 0, 0, 0, min(len(played) // 3, 31)])
    return local, glob, pos


def assemble(local, glob, prefix):
    """Fields of a partial action. The common history is never modified."""
    first = prefix[0]
    if first < 67:
        paired = first >= 54
        r = first - (54 if paired else 41)
        local[r, 5] = 3
        stage, meta = 1 + paired, (r, 1, 1, 0)
    elif first < 93 or first == 131:
        paired = first == 131
        if paired and len(prefix) == 1:
            glob[2] = 4
            return
        r = prefix[int(paired)] - (67 if paired else 80)
        local[r, 5] = 4
        wings = prefix[1 + paired:]
        if wings:
            local[wings[-1] - 15 * paired, 5] += 1 + paired
        stage = 5 if paired else 3
        meta = (r, 1, 2 - len(wings), wings[-1] - 14 * paired if wings else 0)
    elif first != 132:
        straight = first >= 115
        s = first - (115 if straight else 105)
        stage, meta = 6 if straight else 7, (s, 0, 1, s)
    elif len(prefix) == 1:
        glob[2] = 8
        return
    else:
        s = prefix[1] - 93
        if len(prefix) == 2:
            stage, meta = 9, (s, 0, 1, s)
        else:
            n = prefix[2] - prefix[1] + 1
            local[s:s+n, 5] = 3
            if len(prefix) == 3:
                stage, meta = 10, (s, n, n, 0)
            else:
                paired = prefix[-1] >= 15
                local[prefix[-1] - 15 * paired, 5] += 1 + paired
                stage, meta = 11 + paired, (s, n, n - len(prefix) + 3, prefix[-1] - 14 * paired)
    glob[2] = stage
    glob[25:29] = meta


@lru_cache(maxsize=1)
def weights():
    with ZipFile(BytesIO(checked("hd-net.pt"))) as z:
        def w(i):
            raw = z.read(f"slim_it18600_ema_bf16/data/{i}")
            return (np.frombuffer(raw, "<u2").astype(np.uint32) << 16).view(np.float32)

        blocks = []
        for i in range(3, 69, 11):
            block = [w(i+j) for j in range(11)]
            qkv = np.concatenate(block[1:4]).reshape(-1, 384)
            blocks.append((block[0], qkv, block[4].reshape(384, 384),
                           block[5], block[6].reshape(-1, 384), block[7].reshape(384, 384),
                           block[8], block[9].reshape(-1, 384), block[10].reshape(384, -1)))
        return (w(0).reshape(16, 384), w(1).reshape(64, 384), w(2).reshape(960, 384),
                blocks, w(69), w(70).reshape(10, 384), w(71), w(72).reshape(11, 384), w(73))


def norm(x, scale):
    return x * (1 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6)) * scale


def softmax(x):
    x -= x.max(axis=-1, keepdims=True)
    np.exp(x, out=x)
    x /= x.sum(axis=-1, keepdims=True)
    return x


class Actor:
    """One object per seat per deal. Position is recovered only from public moves."""
    def __init__(self):
        self.times = []
        self.kv = np.empty((6, 2, 16, 2, 64, 64), np.float32)
        self.seat = None
        self.overridden = False

    def step(self, local, glob, pos):
        field, table, meta, blocks, scale, la, lb, ga, gb = weights()
        if self.times and pos <= self.times[-1]:
            raise ValueError("reused cache or non-monotone action history")
        self.times.append(pos)
        if self.times[0] <= pos - 64:
            past = sum(t <= pos - 64 for t in self.times)
            del self.times[:past]
            if len(self.times) > 1:
                self.kv[..., :len(self.times)-1, :] = self.kv[..., past:past+len(self.times)-1, :]
        count = len(self.times)
        x = field.copy()
        x[:15] += table[local + RANK_SLOTS].sum(axis=1)
        x[15] += meta[glob + GLOBAL_SLOTS].sum(axis=0)
        cos, sin = COS[pos], SIN[pos]
        for j, (n1, t1, t2, n2, f1, f2, n3, gate, down) in enumerate(blocks):
            qkv = (norm(x, n1) @ t1.T).reshape(16, 10, 64)
            rotary = qkv[:, :8]
            a, b = rotary[..., ::2], rotary[..., 1::2]
            a[:], b[:] = a * cos - b * sin, a * sin + b * cos
            q = qkv[:, :6].reshape(16, 2, 3, 64)
            k, v = self.kv[j, :, :, :, :count, :]
            k[:, :, -1] = qkv[:, 6:8]
            v[:, :, -1] = qkv[:, 8:]
            temporal = softmax((q @ k.swapaxes(-1, -2)) * 0.125) @ v
            x += temporal.reshape(16, 384) @ t2.T
            q, k, v = (norm(x, n2) @ f1.T).reshape(16, 3, 6, 64).transpose(1, 2, 0, 3)
            cross = softmax((q @ k.swapaxes(1, 2)) * 0.125) @ v
            x += cross.transpose(1, 0, 2).reshape(16, 384) @ f2.T
            h = norm(x, n3) @ gate.T
            z = h[:, :768]
            x += (z / (1 + np.exp(np.clip(-z, -80, 80))) * h[:, 768:]) @ down.T
        x = norm(x, scale)
        logits = x[:15] @ la.T + lb
        return np.concatenate([*(logits[:n, i] for i, n in enumerate(LIMITS)), ga @ x[15] + gb])

    def choose(self, v, allowed=None):
        if v.landlord is None or self.seat not in (None, v.seat):
            raise ValueError("a fixed seat and contract are required")
        self.seat = v.seat
        self.overridden = False
        local, glob, pos = observation(v)
        indices = range(len(v.actions)) if allowed is None else allowed
        legal = [(i, tokens(v.actions[i])) for i in indices]
        raw = [tokens(m) for m in v.actions] if allowed is not None else []
        prefix = []
        while True:
            logits = self.step(local, glob, pos + len(prefix))
            choices = sorted({seq[len(prefix)] for _, seq in legal})
            choice = max(choices, key=logits.__getitem__)
            if raw:
                full = sorted({seq[len(prefix)] for seq in raw})
                if max(full, key=logits.__getitem__) != choice:
                    self.overridden = True
                    raw = []
                else:
                    raw = [seq for seq in raw if seq[len(prefix)] == choice]
            legal = [(i, seq) for i, seq in legal if seq[len(prefix)] == choice]
            prefix.append(choice)
            if len(legal[0][1]) == len(prefix):
                if len(legal) != 1:
                    raise ValueError("ambiguous token sequence")
                return legal[0][0]
            assemble(local, glob, prefix)
