"""Experimental V3. Fit a landlord outcome model, change only the public bid."""
from collections import Counter
from math import exp, log
from statistics import fmean, pstdev

from engines.doudizhu import player
from projects.doudizhu.rules import Hand, View

NAMES = ("K", "A", "2", "low_joker", "high_joker", "rocket", "bombs", "triples",
         "pairs", "low_singles", "straight_length", "pair_chain", "triple_chain")
THRESHOLDS = (0.46, 0.56, 0.66)
EPOCHS, LEARNING_RATE, L2 = 80, 0.25, 0.005


def features(hand: Hand) -> tuple[int, ...]:
    if len(hand) != 17:
        raise ValueError("only opening hands may be evaluated")
    c = Counter(hand)

    def longest(width):
        best = length = 0
        for rank in range(12):
            length = length + 1 if c[rank] >= width else 0
            best = max(length, best)
        return best

    return (c[10], c[11], c[12], c[13], c[14], c[13] * c[14],
            sum(n == 4 for n in c.values()), sum(n == 3 for n in c.values()),
            sum(n == 2 for n in c.values()), sum(c[i] == 1 for i in range(7)),
            longest(1), longest(2), longest(3))


def _sigmoid(z):
    return 1 / (1 + exp(-z))


def _standardize(model, x):
    return tuple((val - avg) / s for val, avg, s in zip(x, model["mean"], model["scale"], strict=True))


def _logit(model, x):
    return model["bias"] + sum(weight * z for weight, z in zip(
        model["weights"], _standardize(model, x), strict=True))


def fit(samples, calibration):
    """Full-batch logistic regression and intercept-only calibration on separate deals."""
    data, labels = zip(*samples)
    columns = list(zip(*data))
    base = fmean(labels)
    model = {"mean": list(map(fmean, columns)), "scale": [pstdev(col) or 1.0 for col in columns],
             "bias": log(base / (1 - base)), "weights": [0.0] * len(NAMES)}
    rows = [_standardize(model, x) for x in data]
    weights = model["weights"]
    for _ in range(EPOCHS):
        grad = [0.0] * len(weights)
        bias_grad = 0.0
        for x, y in zip(rows, labels):
            err = _sigmoid(model["bias"] + sum(w * a for w, a in zip(weights, x))) - y
            bias_grad += err
            for k, a in enumerate(x):
                grad[k] += err * a
        model["bias"] -= LEARNING_RATE * bias_grad / len(rows)
        for k, g in enumerate(grad):
            weights[k] -= LEARNING_RATE * (g / len(rows) + L2 * weights[k])
    # Re-center probability on the calibration split, keeping all slopes fixed.
    logits = [_logit(model, x) for x, _ in calibration]
    observed = fmean(y for _, y in calibration)
    low, high = -16.0, 16.0
    for _ in range(48):
        shift = (low + high) / 2
        if fmean(_sigmoid(t + shift) for t in logits) < observed:
            low = shift
        else:
            high = shift
    model["offset"] = (low + high) / 2
    model["names"] = list(NAMES)
    model["thresholds"] = list(THRESHOLDS)
    return model


def predict(model, hand: Hand) -> float:
    return _sigmoid(_logit(model, features(hand)) + model["offset"])


def choose(view: View, model: dict) -> int:
    if view.landlord is not None:
        return player.choose(view, "v2")
    p = predict(model, view.hand)
    bid = sum(p >= cutoff for cutoff in model["thresholds"])
    offer = bid if bid > view.bid else 0
    return next(i for i, move in enumerate(view.actions) if move.rank == offer)
