"""NumPy scorer for the DouZero-ResNet baseline in the AlphaDou repository.

Only the published model I/O convention is used. No hidden hands, native project
modules or executable checkpoints. Weights stay in the ignored research cache.
"""
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

from benchmarks.doudizhu.douzero import ROLES, encode
from benchmarks.doudizhu.weights import CACHE
from projects.doudizhu.rules import DECK, View, remove

REVISION = "13e740c08c3b653c2bef6ca345fc8fa6adc7d362"
DIGESTS = {
    "landlord": "df11501facc740b10bb5f8ea32e7476b4aa32af9eff4371ffb6c27aef85009ef",
    "landlord_down": "ab356cd313e871f2cc0ad33018e5aa3b2a8b5524e22c5731a6465152c7ff20b7",
    "landlord_up": "a4b502fa1a7a04b2cce34c404e7f6f5c5c6b54e7865c1129b136e1e5aa28e72c",
}


def archive(role, download=False):
    digest = DIGESTS[role]
    path = CACHE / f"Res-{role}.ckpt"
    if download and not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        url = f"https://raw.githubusercontent.com/RuBP17/AlphaDou/{REVISION}/baseline/best/{role}.ckpt"
        with urlopen(url, timeout=60) as response:
            data = response.read(16 << 20)
        if sha256(data).hexdigest() != digest:
            raise ValueError("wrong residual checkpoint download")
        path.write_bytes(data)
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError("wrong residual checkpoint")
    return ZipFile(BytesIO(data))


@lru_cache(maxsize=3)
def load(role):
    conv, linear = {}, []
    with archive(role) as z:
        def data(i):
            return np.frombuffer(z.read(f"archive/data/{i}"), dtype="<f4")

        # Fuse batch norm at inference, then use one matrix multiply per convolution.
        for k in range(0, 96, 6):
            scale = data(k + 1) / np.sqrt(data(k + 4) + 1e-5)
            w = data(k).reshape(len(scale), -1) * scale[:, None]
            conv[k] = (w, data(k + 2) - data(k + 3) * scale)
        for k in range(96, 104, 2):
            b = data(k + 1)
            linear.append((data(k).reshape(len(b), -1), b))
    return conv, linear


def observation(v: View, selected):
    ll = v.landlord
    if ll is None:
        raise ValueError("contract required")
    up, down = (ll + 2) % 3, (ll + 1) % 3
    role = ROLES[(v.seat - ll) % 3]
    # These are constants of the baseline's player encoder, not live auction data.
    meta = ([1, .5, 1, 1, 1, 1, 1, 5, -4, 1, 1, 1, 1, 1, 1] if v.seat == ll else
            [1, .2, 1, 1, 3.5, 1, 1, 5, 4, 1.035, 1, .15, 1, 2.5, 1.2])
    z = np.full((len(selected), 40, 54), -1, dtype=np.float32)
    z[:, 0] = [encode(v.actions[i].cards) for i in selected]
    z[:, 1] = 0
    z[:, 1, [v.counts[ll] - 1, 19 + v.counts[up], 36 + v.counts[down]]] = 1
    z[:, 2] = encode(v.hand)
    played = [[], [], []]
    remaining = list(v.bottom)
    history = []
    for p, m in v.history:
        if m.kind != "bid":
            history.append(m.cards)
            played[p].extend(m.cards)
            if p == ll:
                for r in m.cards:
                    if r in remaining:
                        remaining.remove(r)
    z[:, 3] = encode(remove(DECK, (*v.hand, *played[0], *played[1], *played[2])))
    z[:, 4] = encode(tuple(remaining))
    for row, seat in enumerate((ll, up, down), start=5):
        z[:, row] = encode(tuple(played[seat]))
    for i, action in enumerate(history[-32:]):
        z[:, -1 - i] = encode(action)
    return role, z, np.array(meta, dtype=np.float32)


def forward(role, z, meta):
    conv, linear = load(role)

    def layer(x, k, stride):
        w, b = conv[k]
        if w.shape[1] == x.shape[-1]:
            return x[:, ::stride] @ w.T + b
        # Contiguous (batch, position, channel, kernel) matches [out,in,3] weights.
        pad = np.zeros((x.shape[0], x.shape[1] + 2, x.shape[2]), np.float32)
        pad[:, 1:-1] = x
        windows = np.lib.stride_tricks.sliding_window_view(pad, 3, axis=1)[:, ::stride]
        rows = windows.reshape(-1, w.shape[1])
        return (rows @ w.T + b).reshape(x.shape[0], -1, len(b))

    x = np.maximum(0, layer(z.transpose(0, 2, 1), 0, 2))
    for base in (6, 36, 66):
        for block, stride in ((base, 2), (base + 18, 1)):
            skip = layer(x, base + 12, 2) if stride == 2 else x
            y = np.maximum(0, layer(x, block, stride))
            x = np.maximum(0, layer(y, block + 6, 1) + skip)
    v = np.empty((len(z), 1340), dtype=np.float32)
    v[:, :60] = np.tile(meta, 4)
    v[:, 60:] = x.transpose(0, 2, 1).reshape(len(z), -1)
    for w, b in linear:
        a = v @ w.T + b
        v = np.maximum(a, a * .01)
    return v.ravel()


if __name__ == "__main__":
    for role in ROLES:
        with archive(role, download=True):
            print(role, DIGESTS[role])
