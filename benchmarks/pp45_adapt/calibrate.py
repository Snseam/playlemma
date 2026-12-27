"""Single frozen-policy self-play pass and a regularized correction to action values."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from research.pp45.adapt import BASE, episode, initial
from .train import BONUSES, HERE, REPEATS, digest, load, save, scores, selected

PENALTIES = (100, 500, 2000)
N = 1024
FILE = HERE / "calibration.json"


def design(head, x):
    """Represent an alternative relative to the E7 action, using only public information."""
    h = np.tanh(x[:, :BASE] @ head.hidden[:BASE] + head.bias)
    prior = h @ head.output * 10
    # x contains 7 common inputs, then the 13 descriptors of each action.
    diff = x[:, 20:33] - x[:, 7:20]
    delta = np.column_stack((diff, x[:, BASE:]))
    # Full shutout is worth 30. Late play and uncontested leads have different risks.
    contexts = (x[:, 1] == 1, x[:, 3], x[:, 4])
    phi = np.column_stack((h, delta, *(delta * z[:, None] for z in contexts)))
    return phi, prior


def correction(phi, residual, penalty):
    if penalty <= 0:
        raise ValueError("Regularization required")
    system = phi.T @ phi + penalty * np.eye(phi.shape[1])
    return np.linalg.solve(system, phi.T @ residual)


def train_one(task):
    b, seed = task
    start = perf_counter()
    head = initial(load(), "tuned", b, seed)
    stream = selected(seed)
    blocks = []
    for _ in range(N):
        scanned, s = next(stream)
        blocks.extend(episode(s, b, head, scores))
    sampled = perf_counter()
    x = np.vstack([x for x, _ in blocks])
    y = 10 * np.concatenate([y for _, y in blocks])
    phi, prior = design(head, x)
    weights = [correction(phi, y - prior, p).tolist() for p in PENALTIES]
    data = np.column_stack((x, y)).astype("<f8")
    return dict(bonus=b, seed=seed, scanned=scanned, decisions=len(blocks), rollouts=len(y),
                data=sha256(data.tobytes()).hexdigest(), coefficients=weights,
                collect_s=round(sampled - start, 5), fit_s=round(perf_counter() - sampled, 5))


def run(check=False, jobs=4):
    if not check and FILE.exists():
        raise FileExistsError(FILE)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        records = list(pool.map(train_one, [(b, s) for b in BONUSES for s in REPEATS]))
    spec = dict(source=digest(HERE / "calibrate.py"), first_trial=digest(HERE / "results.json"),
                deals=N, penalties=list(PENALTIES))
    if check:
        saved = json.loads(FILE.read_bytes())
        for old, new in zip(saved.pop("runs"), records, strict=True):
            np.testing.assert_allclose(old.pop("coefficients"), new.pop("coefficients"),
                                       atol=1e-8, rtol=1e-8)
            if any(old[k] != new[k] for k in old if k not in ("collect_s", "fit_s")):
                raise ValueError("Different calibration targets")
        if spec != saved:
            raise ValueError("Calibration setup changed")
        print("Calibration reproduced")
    else:
        save(FILE, dict(**spec, runs=records))
        print("Self-play runs", len(records), "weights per rule", len(records[0]["coefficients"][0]))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "check"))
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.mode == "check", args.jobs)
