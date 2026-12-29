"""CPU implementation of the Yomi-FTT v1.0 field encoder and reverse count decoder.

Architecture and external model by ysyms, MIT (YOMI_LICENSE.md). Use the
pinned checkpoint's raw little-endian tensors. Neither a pickle loader nor
any remote model code is used. This module never reads a referee State.
"""

from __future__ import annotations

from functools import cache
from hashlib import blake2b, sha256
from io import BytesIO
from math import comb
from zipfile import ZipFile
import numpy as np

from benchmarks.doudizhu import hyper
from benchmarks.doudizhu.open_weights import CACHE, HD_REV
from .core import check, encoded

FILE = CACHE / "yomi-ftt-v1.0.pt"
SOURCE = f"https://huggingface.co/ysyms/HyperDou/resolve/{HD_REV}/yomi_ftt_v1.0.pt"
SHA = "905db1a8ef48b16fa4822749e3807861d88f6261731b51a32ba5b24fd9d57315"
COUNTS = np.arange(5, dtype=np.int32)
COMB = np.array([[comb(n, r) for r in range(5)] for n in range(21)], dtype=np.float64)


def fetch():
    from urllib.request import urlopen

    if not FILE.exists():
        with urlopen(SOURCE, timeout=60) as f:
            contents = f.read(17_000_000)
        check(sha256(contents).hexdigest() == SHA, "different Yomi weights")
        FILE.parent.mkdir(parents=True, exist_ok=True)
        with FILE.open("xb") as f:
            f.write(contents)
    weights()


@cache
def weights():
    raw = FILE.read_bytes()
    check(sha256(raw).hexdigest() == SHA, "Yomi weights changed")
    prefix = "yomi_ftt_v1.0.pt/data/"
    with ZipFile(BytesIO(raw)) as z:
        tensors = [np.frombuffer(z.read(prefix + str(i)), dtype="<f4") for i in range(81)]
    check(all(np.isfinite(a).all() for a in tensors), "nonfinite weights")
    return tensors


def norm(x, weight):
    return x * weight / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + np.finfo(np.float32).eps)


def sigmoid(x):
    return 1 / (1 + np.exp(np.clip(-x, -80, 80)))


def encode(local, glob):
    w = weights()
    x = np.vstack([w[9].reshape(15, 256), w[0]])
    for j in range(8):
        x[:15] += w[1 + j].reshape(8, 256)[local[:, j]]
    for j in range(30):
        x[15] += w[10 + j].reshape(32, 256)[glob[j]]
    for i in range(40, 68, 7):
        pre, packed, out, post, gate, ff, proj = w[i : i + 7]
        qkv = norm(x, pre) @ packed.reshape(768, 256).T
        q, k, v = qkv.reshape(16, 3, 8, 32).transpose(1, 2, 0, 3)
        attn = hyper.softmax(q @ k.transpose(0, 2, 1) * np.float32(32**-0.5))
        x += (attn @ v).transpose(1, 0, 2).reshape(16, 256) @ out.reshape(256, 256).T
        h = norm(x, post)
        g = h @ gate.reshape(512, 256).T
        x += (g * sigmoid(g) * (h @ ff.reshape(512, 256).T)) @ proj.reshape(256, 512).T
    return norm(x, w[68])


def predict(field, h, last, a, b, c):
    """GRU update given the public field encoding and remaining free slots."""
    w = weights()
    rem = np.empty((len(a), 4), dtype=np.float32)
    rem[:, 0], rem[:, 1], rem[:, 2], rem[:, 3] = a / 20, b / 20, c / 4, a / (a + b)
    emb = np.broadcast_to(field, (len(a), 256))
    inputs = np.column_stack((emb, w[69].reshape(6, 32)[last], rem @ w[70].reshape(32, 4).T + w[71]))
    r, z, u = np.split(inputs @ w[72].reshape(768, 320).T + w[74], 3, axis=1)
    rr, zz, uu = np.split(h @ w[73].reshape(768, 256).T + w[75], 3, axis=1)
    gate = sigmoid(z + zz)
    hidden = gate * h + (1 - gate) * np.tanh(u + sigmoid(r + rr) * uu)
    y = norm(np.column_stack((hidden, emb)), w[76]) @ w[77].reshape(256, 512).T + w[78]
    return hidden, (y * sigmoid(y)) @ w[79].reshape(5, 256).T + w[80]


def probabilities(a, b, c, residual, temperature):
    # Number of ways to put c indistinguishable rank cards into the two
    # free slot sets. Normalisation absorbs C(a+b,c).
    x = COUNTS[None, :]
    ways = COMB[a[:, None], x] * COMB[b[:, None], np.maximum(0, c - x)] * (x <= c)
    scaled = residual.astype(float) * temperature
    z = np.where(ways > 0, scaled, -np.inf)
    y = ways * np.exp(z - z.max(1, keepdims=True))
    return y / y.sum(1, keepdims=True)


def inputs(v):
    check(v.landlord is not None, "auction has no visible bottom")
    x, g, _ = hyper.observation(v)
    check(np.min(x) >= 0 and np.max(x) < 8 and np.min(g) >= 0 and np.max(g) < 32, "observation limits")
    role = int(g[5])
    a = np.maximum(0, x[:, 4] - x[:, 2]) if role == 2 else np.zeros(15, dtype=np.int32)
    b = np.maximum(0, x[:, 4] - x[:, 3]) if role == 1 else np.zeros(15, dtype=np.int32)
    pool = x[:, 7] - a - b
    check(pool.min() >= 0 and x[:, 7].sum() == g[15] + g[16], "unseen inventory")
    return x, g, a, b, pool


def sample(v, n=48, beta=0.82):
    local, g, left, right, pool = inputs(v)
    n1, n2 = int(g[15]), int(g[16])
    a, b = np.full(n, n1 - left.sum(), np.int32), np.full(n, n2 - right.sum(), np.int32)
    e = encode(local, g)
    h = np.broadcast_to(e[15], (n, 256))
    output = np.tile(left, (n, 1))
    previous = np.full(n, 5, np.int32)
    seed = blake2b(encoded([local.tolist(), g.tolist(), n]), digest_size=8, person=b"DDZcount").digest()
    rng = np.random.default_rng(int.from_bytes(seed, "little"))
    # Randomized Latin hypercube per field. A world has no access to an
    # opponent's real cards, future action, or the initial shuffle seed.
    for r in reversed(range(15)):
        c = int(pool[r])
        if c:
            h, logits = predict(e[r], h, previous, a, b, c)
            prob = probabilities(a, b, c, logits, beta)
            u = (rng.permutation(n) + rng.random(n)) / n
            k = (np.cumsum(prob, axis=1)[:, :4] <= u[:, None]).sum(1).astype(np.int32)
            output[:, r] += k
            a -= k
            b -= c - k
        previous = output[:, r]
    other = local[:, 7] - output
    check(
        not a.any()
        and not b.any()
        and (output >= left).all()
        and (other >= right).all()
        and (output.sum(1) == n1).all()
        and (other.sum(1) == n2).all(),
        "card count mismatch",
    )
    return np.stack((output, other), 1).astype(np.uint8)


if __name__ == "__main__":
    fetch()
    print(SHA)
