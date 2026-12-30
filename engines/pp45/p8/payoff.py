"""Forecast both raw score and first-out probability from sampled successor states."""

from functools import cache
from hashlib import sha256
from pathlib import Path

import numpy as np
from ..p3 import native, check

HERE = Path(__file__).resolve().parent
WIDTH = 120
HEADS = 3


def read(name, expected):
    data = (HERE / name).read_bytes()
    check(sha256(data).hexdigest() == expected, "incorrect PP45 model " + name)
    return np.frombuffer(data, "<f4")


@cache
def engine():
    from challenge.student import H

    lib = native.library(HERE / "payoff.cpp")
    lib.successor.argtypes = [H, native.P, native.INT, native.P, native.INT, native.P]
    lib.successor.restype = native.INT
    return lib


def features(v, ids, hands, raw, alt):
    """One row per action and sampled assignment, in that order."""
    from v12.accelerator import Fast
    from challenge.student import H, pack

    k, n = len(ids), len(hands)
    _, us, _, _, _, moves = Fast._args(v, ids)
    worlds = (H * n)(*map(pack, hands))
    z = np.empty((k, n, 104), np.float32)
    check(engine().successor(us, moves, k, worlds, n, z.ctypes.data) == k * n, "hypothesis features")
    x = np.empty((k, n, WIDTH), np.float32)
    x[:, :, :104] = z
    x[:, :, 104] = float(v.target is not None)
    x[:, :, 105] = len(v.history) / 35.0
    x[:, :, 106] = float(not v.history)
    x[:, :, 107] = sum(not m.cards for _, m in v.history) / 10.0
    a, b = raw[:, 0], alt[:, 0]
    x[:, :, 108] = a / 10.0
    x[:, :, 109] = raw[:, 1]
    x[:, :, 110] = b / 10.0
    x[:, :, 111] = alt[:, 1]
    x[:, :, 112] = a * b < 0
    x[:, :, 113] = raw[:, 1] != alt[:, 1]
    x[:, :, 114] = abs(a - b) / 10.0
    x[:, :, 115] = np.abs(a) >= 25
    x[:, :, 116] = np.abs(b) >= 25
    x[:, :, 117] = a * raw[:, 1] < 0
    x[:, :, 118] = b * alt[:, 1] < 0
    x[:, :, 119] = np.sign(a - b)
    return x


@cache
def networks():
    weights = read("p5.bin", "75b3bb88939a1e8cbb42d907493d69e204b2b6b7a9c09219d63821d65e484113")
    shapes = [(WIDTH, 64), (64,), (64, 32), (32,), (32, 4), (4,)]
    ensemble = []
    for _ in range(HEADS):
        params = []
        for shape in shapes:
            n = int(np.prod(shape))
            params.append(weights[:n].reshape(shape))
            weights = weights[n:]
        ensemble.append(params)
    check(not len(weights), "unexpected network length")
    return ensemble


def predict(z):
    """Predict remaining raw score and chance to go out first, from the root seat."""
    x = z.reshape(-1, WIDTH)

    def one(params):
        a, b, c, d, e, f = params
        y = np.maximum(np.maximum(x @ a + b, 0.0) @ c + d, 0.0) @ e + f
        points = 0.4 * x[:, 108] + 0.6 * x[:, 110] + y[:, 0]
        win = 1 / (1 + np.exp(-np.clip(y[:, 1], -20.0, 20.0)))
        return np.stack([10 * points, win], axis=1)

    return np.mean([one(p) for p in networks()], axis=0).reshape(*z.shape[:-1], 2)
