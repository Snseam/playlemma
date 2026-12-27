"""Small, CPU-only DDZ54 policy. The runtime uses no numerical libraries."""
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path

from engines.doudizhu import player, proof
from projects.doudizhu.rules import DECK, NAMES, PASS, TRUMPS, View, remove

WEIGHTS = Path(__file__).with_name("compact.json")
FAMILIES = tuple(NAMES)


def _straight(c, threshold):
    span = current = 0
    for rank in range(12):
        current = current + 1 if c[rank] >= threshold else 0
        span = max(span, current)
    return span


def _parts(c):
    histogram = Counter(c.values())
    return [histogram[1] / 7, histogram[2] / 5, histogram[3] / 3, histogram[4],
            min(c[13], c[14]), sum(c[i] == 1 for i in range(8)) / 6,
            max(0, _straight(c, 1) - 4) / 5, max(0, _straight(c, 2) - 2) / 4,
            sum(c[i] for i in range(11, 15)) / 5]


def features(v: View):
    """The same visible features for the trainer and for live, single-position inference."""
    ll = v.landlord
    if ll is None:
        raise ValueError("play features require a landlord")
    nxt, prev = (v.seat + 1) % 3, (v.seat - 1) % 3
    target = v.target
    c = Counter(v.hand)
    n = len(v.hand)
    ally = v.leader is not None and v.allies(v.seat, v.leader)
    same = v.allies(v.seat, nxt)
    unseen = Counter(DECK)
    unseen.subtract(c)
    for _, m in v.history:
        unseen.subtract(m.cards)
    danger = min(v.counts[i] for i in (nxt, prev) if not v.allies(v.seat, i))
    context = [v.seat == ll, same, target is not None, ally,
               (target.rank + 1) / 15 if target else 0, n / 20,
               v.counts[nxt] / 20, v.counts[prev] / 20, danger / 20,
               danger <= 3, danger == 1, v.counts[nxt] == 1, v.counts[nxt] <= 3,
               v.counts[prev] <= 3, target is not None and len(target.cards) == 1,
               n <= 5] + _parts(c)
    features = []
    for move in v.actions:
        rest = remove(v.hand, move.cards)
        used = Counter(move.cards)
        rc = Counter(rest)
        other = len(rest)
        in_play = move != PASS
        stronger = 0
        if in_play:
            width = used[move.rank]
            stronger = sum(unseen[r] >= width for r in range(move.rank + 1, 15))
        split = [any(rc[r] and c[r] == size for r in used) for size in (2, 3, 4)]
        controls = sum(used[i] * (i - 9) for i in range(10, 15))
        ranks = [move.rank / 14 if in_play else 0,
                 sum(move.cards) / (14 * max(1, len(move.cards))),
                 len(move.cards) / 10, controls / 10, in_play and stronger == 0, stronger / 10,
                 move.rank >= 11, move.rank >= 12, move.rank >= 13, move.kind in TRUMPS,
                 0 < other <= 2, n <= 8 and other > 0 and player.min_leads(rest) == 1,
                 (player.min_leads(rest) / 5 if n <= 8 else 0)]
        features.append(context + [move.kind == kind for kind in FAMILIES] + split + ranks + _parts(rc))
    return features


@lru_cache(maxsize=1)
def load():
    return json.loads(WEIGHTS.read_text())


def _score(x, model):
    # Model has already absorbed training feature normalization.
    total = 0.0
    for w, b, out in zip(model["weights"], model["bias"], model["head"], strict=True):
        total += max(0, b + sum(a * t for a, t in zip(x, w, strict=True))) * out
    return total


def predict(v: View):
    model = load()
    return [_score(x, model) for x in features(v)]


def scores(v: View, objective="win"):
    if v.landlord is None:
        return [float(r[0]) for r in player.evaluate(v, objective)], None
    if len(v.actions) == 1:
        return [0.0], None
    if objective == "net":
        # Keep V2's separate, multiplier-aware utility for net review.
        return [float(r[0]) for r in player.evaluate(v, objective)], None
    predictions = predict(v)
    certificate = proof.try_solve(v)
    if certificate and certificate.winners:
        for i in certificate.winners:
            predictions[i] += 1000
    for i, move in enumerate(v.actions):
        if len(move.cards) == len(v.hand):
            predictions[i] += 2000
    return predictions, certificate


def choose(v: View) -> int:
    values, _ = scores(v)
    return max(range(len(values)), key=values.__getitem__)
