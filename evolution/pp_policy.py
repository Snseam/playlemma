"""Public-view residuals over the frozen PP45 root network's close calls."""
from collections import Counter

from compact.nine import finish
from pp45.engine import remove
from pp45.player import View
from v11.policy import shortlist

STAGES = ("opening", "middle", "endgame")
FEATURES = ("intervene", "gap", "length", "power", "bomb", "split", "singles",
            "pairs", "triples", "bombs_left", "high_left", "last_single",
            "threat_length", "urgent_power", "lead_length")
ZERO = (0.,) * len(FEATURES)
GAP = .06
MIN_COST = .025
MIN_GAP_WEIGHT = .25


def validate(head):
    if (not isinstance(head, dict) or head.keys() != {"base", *STAGES}
            or head["base"] not in ("deep", "late")):
        raise ValueError("invalid phased base or stages")
    for name in STAGES:
        w = head[name]
        if (not isinstance(w, list) or len(w) != len(FEATURES)
                or any(type(x) not in (int, float) or not -20 <= x <= 20 for x in w)
                or (any(w) and (w[0] > -MIN_COST or w[1] < MIN_GAP_WEIGHT))):
            raise ValueError("invalid phased weights")


def stage(view):
    return STAGES[(15 - len(view.hand)) // 5]


def native(view, root):
    """Use the same V12 root/top-six as deep and late, with a tighter gap."""
    if not isinstance(view, View) or not view.actions:
        raise ValueError("non-terminal PP45 View required")
    if len(view.actions) == 1 or view.opp_n == 1 or finish(view, True) is not None:
        return {}
    scores = root.infer(view, (), 0)[0]
    ids = shortlist(view, scores, 6, GAP, 0)
    return {i: scores[i] for i in ids} if len(ids) > 1 else {}


def _features(view, action):
    move = view.actions[action]
    left = remove(view.hand, move.cards)
    counts = Counter(left)
    groups = Counter(counts.values())
    size, rank = len(move.cards), (move.rank - 3) / 13
    return (size / 5, rank, move.kind == "bomb", len(counts.keys() & set(move.cards)),
            groups[1] / 3, groups[2] / 2, groups[3], groups[4],
            sum(card >= 13 for card in left), (left[0] - 3) / 13 if len(left) == 1 else 0.,
            size == view.opp_n, rank if view.opp_n <= 3 else 0.,
            size / 5 if view.target is None else 0.)


def menu(view, base, scores):
    """Never replace a search decision by the network argmax, even on ties."""
    if base not in scores or len(scores) < 2:
        return (base,), (ZERO,)
    ids = (base, *(i for i in scores if i != base))[:4]
    origin = _features(view, base)
    vectors = [ZERO]
    for i in ids[1:]:
        delta = (a - b for a, b in zip(_features(view, i), origin, strict=True))
        vectors.append((1., -abs(scores[i] - scores[base]) / GAP, *delta))
    return ids, tuple(vectors)


def score(weights, vector):
    return sum(a * b for a, b in zip(weights, vector, strict=True))


def pick(weights, vectors):
    return max(range(len(vectors)), key=lambda j: score(weights, vectors[j]))


def choose(view, base, head, root):
    weights = head[stage(view)]
    if not any(weights):
        return base
    ids, vectors = menu(view, base, native(view, root))
    return ids[pick(weights, vectors)]
