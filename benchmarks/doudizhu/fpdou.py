"""FPDou final checkpoints. Reproduce the distributional public-evaluation network."""
from functools import lru_cache
from io import BytesIO
from zipfile import ZipFile

import numpy as np

from benchmarks.doudizhu.douzero import ROLES
from benchmarks.doudizhu.open_weights import bundle
from projects.doudizhu.rules import DECK, remove


@lru_cache(maxsize=4096)
def encode(hand):
    matrix = np.zeros((4, 15), dtype=np.float32)
    for i, n in enumerate(np.bincount(hand, minlength=15)):
        matrix[:n, i] = 1
    return matrix


def action(hand):
    if not hand:
        x = np.zeros((4, 15), dtype=np.float32)
        x[1:, 13:] = 1
        return x
    return encode(hand)


def inputs(v):
    role = ROLES[(v.seat - v.landlord) % 3]
    played = [[], [], []]
    left = remove(DECK, v.hand)
    bottom = list(v.bottom)
    history = []
    for seat, move in v.history:
        if move.kind != 'bid':
            history.append(move.cards)
            played[seat].extend(move.cards)
            left = remove(left, move.cards)
            if seat == v.landlord:
                for r in move.cards:
                    if r in bottom:
                        bottom.remove(r)
    x = np.zeros((len(v.actions), 69, 4, 15), dtype=np.float32)
    x[:, 0] = [action(m.cards) for m in v.actions]
    x[:, 1] = encode(v.hand)
    x[:, 2:4] = encode(left)
    for i in range(3):
        x[:, i + 4] = encode(tuple(played[(v.seat - i) % 3]))
    x[:, 7] = encode(tuple(bottom))
    for i, cards in enumerate(history[-60:][::-1]):
        x[:, 8 + i] = action(cards)
    return role, x


@lru_cache(maxsize=3)
def arrays(role):
    with ZipFile(BytesIO(bundle(f"checkpoints/final/{role}_weights.ckpt"))) as z:
        base = z.namelist()[0].split("/")[0]
        return tuple(np.frombuffer(z.read(f"{base}/data/{i}"), "<f4") for i in range(72))


@lru_cache(maxsize=3)
def weights(role):
    raw = arrays(role)
    blocks = []
    for j in range(3, 63, 6):
        scale = raw[j+1] / np.sqrt(raw[j+4] + 1e-5)
        kernel = raw[j].reshape(64, 64, 3, 3).transpose(0, 2, 3, 1).reshape(64, -1)
        blocks.append((kernel * scale[:, None], raw[j+2] - raw[j+3] * scale))
    scale = raw[65] / np.sqrt(raw[68] + 1e-5)
    return (raw[1].reshape(64, 69), raw[2], blocks, raw[63].reshape(2, 64) * scale[:, None],
            (raw[64] - raw[67]) * scale + raw[66], raw[70].reshape(8, 304), raw[71], raw[0])


def logits(role, x):
    start, bias, blocks, final, b2, fc, b3, _ = weights(role)
    # The original 1x1 input convolution has padding 2 and a nonzero bias.
    y = np.empty((len(x), 8, 19, 64), np.float32)
    y[:] = bias
    y[:, 2:6, 2:17] += x.transpose(0, 2, 3, 1) @ start.T
    pad = np.zeros((len(x), 10, 21, 64), np.float32)
    windows = np.lib.stride_tricks.sliding_window_view(pad, (3, 3), axis=(1, 2))
    for k, (w, b) in enumerate(blocks):
        if k % 2 == 0:
            skip = y
        pad[:, 1:-1, 1:-1] = y
        rows = windows.transpose(0, 1, 2, 4, 5, 3).reshape(-1, 576)
        y = (rows @ w.T).reshape(len(x), 8, 19, 64)
        y += b
        if k % 2:
            y += skip
        np.maximum(y, 0, out=y)
    features = (y @ final.T + b2).transpose(0, 3, 1, 2)
    return features.reshape(len(x), 304) @ fc.T + b3


def choose(v, objective="score"):
    if len(v.actions) == 1:
        return 0
    role, x = inputs(v)
    a = np.concatenate([logits(role, x[i:i+32]) for i in range(0, len(x), 32)])
    p = np.exp(a - a.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    if objective == "score":
        return int((p @ weights(role)[-1]).argmax())
    if objective == "winrate":
        return int(p[:, 4:].sum(axis=1).argmax())
    raise ValueError("unsupported objective")
