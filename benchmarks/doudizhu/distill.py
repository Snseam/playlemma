"""Train a small public-policy student from two frozen, pre-trained action scorers."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from benchmarks.doudizhu import douzero as dz
from benchmarks.doudizhu.weights import CACHE
from engines.doudizhu import compact
from projects.doudizhu.rules import deal

HERE = Path(__file__).resolve().parent
FIRST = 61000001
TRAIN, VALID = 768, 96
SEED = 61234567
HIDDEN, EPOCHS, BATCH = 32, 16, 128
DATA = CACHE / "demonstrations.npz"


def collect():
    features, logits, sizes = [], [], []
    for number, seed in enumerate(range(FIRST, FIRST + TRAIN + VALID)):
        # A one-point contract at the designated seat, not chosen from hidden information.
        state = deal(seed)
        while state.landlord is None:
            state = state.step(int(state.turn == seed % 3))
        teacher = "WP" if number % 2 == 0 else "ADP"
        while state.turn is not None:
            v = state.actor()
            i = 0
            if len(v.actions) > 1:
                scores = dz.forward(teacher, *dz.observation(v))
                i = int(np.argmax(scores))
                if not any(len(m.cards) == len(v.hand) for m in v.actions):
                    # ADP has multiplier units, WP has signed win-credit units.
                    scale = 0.15 if teacher == "WP" else 0.28
                    p = np.exp(np.clip((scores - scores.max()) / scale, -30, 0))
                    target = 0.55 * p / p.sum()
                    target[i] += 0.45
                    features.extend(compact.features(v))
                    sizes.append(len(v.actions))
                    logits.extend(target)
            state = state.step(i)
        if number == TRAIN - 1:
            split = len(sizes)
        if (number + 1) % 128 == 0:
            print("teacher deals", number + 1, "positions", len(sizes), flush=True)
    return dict(x=np.array(features, np.float32), y=np.array(logits, np.float32),
                sizes=np.array(sizes, np.int32), split=np.array(split))


def fit(x, y, sizes, split):
    rng = np.random.default_rng(SEED)
    starts = np.cumsum(np.r_[0, sizes])
    split = int(split)
    cut = starts[split]
    avg, scale = x[:cut].mean(axis=0), x[:cut].std(axis=0).clip(0.08)
    x = (x - avg) / scale
    w = rng.normal(0, 0.1, (x.shape[1], HIDDEN)).astype(np.float32)
    b = np.zeros(HIDDEN, np.float32)
    out = rng.normal(0, 0.12, HIDDEN).astype(np.float32)
    params = (w, b, out)
    first = [np.zeros_like(a) for a in params]
    second = [np.zeros_like(a) for a in params]
    steps = 0

    def batch(indices):
        lens = sizes[indices]
        offsets = np.cumsum(np.r_[0, lens])[:-1]
        rows = np.repeat(starts[indices] - offsets, lens) + np.arange(lens.sum())
        xx, yy = x[rows], y[rows]
        hidden = np.maximum(0, xx @ w + b)
        z = hidden @ out
        z -= np.repeat(np.maximum.reduceat(z, offsets), lens)
        p = np.exp(z)
        p /= np.repeat(np.add.reduceat(p, offsets), lens)
        return offsets, xx, yy, hidden, p

    for epoch in range(EPOCHS):
        order = rng.permutation(split)
        for j in range(0, split, BATCH):
            idx = order[j:j + BATCH]
            _, xx, yy, hidden, p = batch(idx)
            error = (p - yy) / len(idx)
            dh = (hidden > 0) * (error[:, None] * out)
            gradients = (xx.T @ dh + 0.0001 * w, dh.sum(axis=0), hidden.T @ error)
            steps += 1
            rate = 0.004 * (1 - 0.75 * epoch / EPOCHS)
            for par, m, v, g in zip(params, first, second, gradients):
                m *= 0.9
                m += 0.1 * g
                v *= 0.999
                v += 0.001 * g * g
                par -= rate * m / (1 - 0.9 ** steps) / (np.sqrt(v / (1 - 0.999 ** steps)) + 1e-8)
    offsets, _, yy, _, p = batch(np.arange(split, len(sizes)))
    slices = zip(offsets, np.r_[offsets[1:], len(yy)])
    accuracy = sum(yy[i:j].argmax() == p[i:j].argmax() for i, j in slices) / len(offsets)
    raw = w / scale[:, None]
    model = {"weights": raw.T.tolist(), "bias": (b - avg @ raw).tolist(), "head": out.tolist()}
    stats = dict(train_positions=split, train_actions=int(cut), validation_positions=len(sizes) - split,
                 validation_actions=len(x) - int(cut), top1=accuracy, epochs=EPOCHS, hidden=HIDDEN,
                 training=[FIRST, FIRST + TRAIN - 1], validation=[FIRST + TRAIN, FIRST + TRAIN + VALID - 1],
                 shuffle_seed=SEED, features=x.shape[1])
    return model, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true", help="regenerate teacher demonstrations")
    parser.add_argument("--save", action="store_true", help="write new model in a clean checkout")
    args = parser.parse_args()
    if args.collect:
        np.savez(DATA, **collect())
    with np.load(DATA, allow_pickle=False) as examples:
        model, stats = fit(**examples)
    encoded = json.dumps(model, separators=(",", ":")) + "\n"
    stats["sha256"] = sha256(encoded.encode()).hexdigest()
    report = json.dumps(stats, indent=2) + "\n"
    print(report)
    if args.save:
        with compact.WEIGHTS.open("x") as f:
            f.write(encoded)
        with (HERE / "distillation.json").open("x") as f:
            f.write(report)
    elif compact.WEIGHTS.read_text() != encoded:
        raise ValueError("different weights, verify NumPy and CPU environment")


if __name__ == "__main__":
    main()
