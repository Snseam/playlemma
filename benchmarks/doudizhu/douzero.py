"""Pinned DouZero inference for DDZ54. Only public observations cross this boundary.

Based on the published Kwai DouZero observation schema and LSTM architecture.
Third-party code and weights are not bundled. Never unpickle checkpoint data.
"""
from collections import Counter
from functools import lru_cache
from io import BytesIO
from pickletools import genops
from zipfile import ZipFile

import numpy as np

from benchmarks.doudizhu.weights import read_checked
from projects.doudizhu.rules import TRUMPS, View

ROLES = ("landlord", "landlord_down", "landlord_up")


@lru_cache(maxsize=8192)
def encode(hand):
    out = np.zeros(54, np.float32)
    for rank, count in Counter(hand).items():
        start = min(4 * rank, 52) if rank < 14 else 53
        out[start:start + count] = 1
    return out


def _one_hot(n, index):
    a = np.zeros(n, np.float32)
    a[index] = 1
    return a


def observation(v: View):
    """Original rank-column ordering, 15 left-padded play actions. Bids are not plays."""
    if v.landlord is None:
        raise ValueError("DouZero 的 WP / ADP 出牌模型不负责叫分")
    role = (v.seat - v.landlord) % 3
    history = []
    last = [()] * 3
    played = [[], [], []]
    bombs = 0
    for seat, move in v.history:
        if move.kind != "bid":
            history.append(move.cards)
            last[seat] = move.cards
            played[seat].extend(move.cards)
            bombs += move.kind in TRUMPS
    unseen = [4] * 13 + [1, 1]
    for card in (*v.hand, *played[0], *played[1], *played[2]):
        unseen[card] -= 1
    pool = tuple(r for r, count in enumerate(unseen) for _ in range(count))
    fields = [encode(v.hand), encode(pool)]
    target = encode(v.target.cards if v.target else ())
    if role == 0:
        up, down = (v.landlord + 2) % 3, (v.landlord + 1) % 3
        fields += [target, encode(tuple(played[up])), encode(tuple(played[down])),
                   _one_hot(17, v.counts[up] - 1), _one_hot(17, v.counts[down] - 1)]
    else:
        mate = 3 - v.landlord - v.seat
        fields += [encode(tuple(played[v.landlord])), encode(tuple(played[mate])), target,
                   encode(last[v.landlord]), encode(last[mate]),
                   _one_hot(20, v.counts[v.landlord] - 1), _one_hot(17, v.counts[mate] - 1)]
    fields.append(_one_hot(15, bombs))
    history = ([()] * 15 + history)[-15:]
    z = np.concatenate([encode(m) for m in history]).reshape(5, 162)
    x = np.empty((len(v.actions), 373 if role == 0 else 484), np.float32)
    x[:, :-54] = np.concatenate(fields)
    x[:, -54:] = [encode(m.cards) for m in v.actions]
    return ROLES[role], z, x


@lru_cache(maxsize=6)
def load(group, role):
    """Read float storages by fixed shapes. genops inspects metadata without executing it."""
    with ZipFile(BytesIO(read_checked(f"{group}-{role}.ckpt"))) as archive:
        keys = [value for op, value, _ in genops(archive.read("archive/data.pkl"))
                if op.name == "BINUNICODE" and value.isdigit()]
        if len(keys) != 16 or len(set(keys[:4])) != 1:
            raise ValueError("unexpected DouZero storage format")

        def data(i):
            return np.frombuffer(archive.read(f"archive/data/{keys[i]}"), dtype="<f4")

        ih, hh, b1, b2 = np.split(data(0), (512 * 162, 512 * 290, 512 * 291))
        lstm = ih.reshape(512, 162), hh.reshape(512, 128), b1 + b2
        dims = [501 if role == "landlord" else 612, 512, 512, 512, 512, 512, 1]
        layers = []
        for n, (inputs, outputs) in enumerate(zip(dims, dims[1:])):
            i = 4 + 2 * n
            layers.append((data(i).reshape(outputs, inputs), data(i + 1).reshape(outputs)))
    return lstm, layers


def forward(group, role, z, x):
    """One recurrent feature per observation, shared by all legal action rows."""
    (ih, hh, bias), layers = load(group, role)
    h = c = np.zeros(128, np.float32)
    for row in z @ ih.T + bias:
        a = row + hh @ h
        gates = 1 / (1 + np.exp(-np.clip(a, -80, 80)))
        c = gates[128:256] * c + gates[:128] * np.tanh(a[256:384])
        h = gates[384:] * np.tanh(c)
    out = np.empty((len(x), x.shape[1] + 128), np.float32)
    out[:, :128] = h
    out[:, 128:] = x
    for w, b in layers[:-1]:
        out = out @ w.T + b
        np.maximum(out, 0, out=out)
    w, b = layers[-1]
    return (out @ w.T + b).ravel()


def choose(v: View, group: str) -> int:
    if len(v.actions) == 1:
        return 0
    return int(np.argmax(forward(group, *observation(v))))
