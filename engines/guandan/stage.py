"""Public-view menus for large hands and for neural policies at all stages."""
from collections import Counter

from projects.guandan.cards import BOMBS, PASS, power, wild
from projects.guandan.game import Observation
from . import policy, tempo

NAMES = ("opening", "middle", "endgame")


def name(obs: Observation) -> str:
    n = len(obs.hand)
    return "opening" if n >= 19 else "middle" if n >= 10 else "endgame"


def _vectors(obs, first, score):
    """Public structural features, independent of the source of the action scores."""
    hand, level, moves = obs.hand, obs.level, obs.moves
    mate = obs.seat ^ 2
    friend = obs.leader == mate
    enemies = {n for s, n in enumerate(obs.counts) if n and s % 2 != obs.seat % 2}
    urgent = min(enemies, default=27) <= 5
    lead = obs.target is None
    heart = wild(level)
    ranks = Counter(c // 4 for c in hand if c != heart)
    stock, _ = tempo._reserve(hand, moves, level)

    def vector(i):
        m = moves[i]
        passed, bomb = m == PASS, m.kind in BOMBS
        size = len(m.cards)
        high = 0 if passed else m.strength(level)[1] / 17
        used = Counter(c // 4 for c in m.cards if c != heart)
        splits = sum(n < ranks[r] for r, n in used.items())
        # Re-pack only the disjoint reserved bombs. Duplicate physical faces
        # are interchangeable, so a spare copy can protect a straight flush.
        left = list(hand)
        for card in m.cards:
            left.remove(card)
        saved = 0
        for reserve in stock:
            rest = left.copy()
            try:
                for card in reserve.cards:
                    rest.remove(card)
            except ValueError:
                continue
            left = rest
            saved += 1
        control = sum(power(c // 4, level) >= 14 for c in left)
        # Keep the same 20 coefficient slots as rerank.FEATURES. Large-hand
        # structure slots measure splits, intact plays, reserves and controls.
        return (
            i != first, score(i), size / len(hand), high, bomb, m.cards.count(heart),
            passed, passed and friend, passed and urgent,
            passed and obs.leader is not None and not obs.counts[obs.leader],
            high * urgent, bomb and urgent, splits, not (passed or bomb or splits),
            saved, control / 4, size in enemies, bool(size and size == obs.counts[mate]),
            lead and size == 1, passed and not obs.counts[mate],
        )

    return vector, stock


def _contrasts(options, vectors):
    origin = vectors[0]
    return tuple(options), tuple(tuple(a - b for a, b in zip(x, origin, strict=True)) for x in vectors)


def native_menu(obs: Observation, ranked, shown=None):
    """Use only actions actually scored by the frozen network, even for imitation."""
    scores = dict(ranked)
    if len(scores) < 2 or (shown is not None and shown not in scores):
        return ()
    vector, _ = _vectors(obs, next(iter(scores)), scores.__getitem__)
    rows = [vector(i) for i in scores]
    if shown is not None:
        rows.append(vector(shown))
    return _contrasts(scores, rows)


def menu(obs: Observation, base, shown=None):
    """At most five distinct plays, with an optional demonstration for fitting only."""
    hand, moves = obs.hand, obs.moves
    if len(hand) <= 9 or len(moves) < 2 or any(len(m.cards) == len(hand) for m in moves):
        return ()
    scores = policy._evaluate(obs, True, "net", False)
    best = max(range(len(moves)), key=lambda i: scores[i].value)
    first = best if base is policy.choose else base(obs)
    vector, stock = _vectors(obs, first, lambda i: scores[i].value / 100)
    lead, mate, level = obs.target is None, obs.seat ^ 2, obs.level
    enemies = {n for s, n in enumerate(obs.counts) if n and s % 2 != obs.seat % 2}
    # Preserve the actual base, pass/retake, a reserve-aware V2 choice, a
    # short lead for partner or pressure on a reply, and a playable bomb.
    picks = [first]
    if not lead:
        picks.append(0)
    picks.append(best)
    ordinary = [i for i, m in enumerate(moves) if m != PASS and m.kind not in BOMBS]
    if ordinary:
        if lead:
            picks.append(max(ordinary, key=lambda i: (
                len(moves[i].cards) == obs.counts[mate], len(moves[i].cards) not in enemies,
                -len(moves[i].cards), scores[i].value)))
        else:
            picks.append(max(ordinary, key=lambda i: (moves[i].strength(level), scores[i].value)))
    if stock:
        picks.append(max((i for i, m in enumerate(moves) if m.kind in BOMBS),
                         key=lambda i: scores[i].value))
    if ordinary:
        picks.append(max(ordinary, key=lambda i: scores[i].value))
        picks.append(min(ordinary, key=lambda i: (moves[i].strength(level), -scores[i].value)))

    options, vectors, seen = [], [], set()
    for i in dict.fromkeys(picks):
        x = vector(i)
        if x[1:] not in seen:
            options.append(i)
            vectors.append(x)
            seen.add(x[1:])
            if len(options) == 5:
                break
    if len(options) < 2:
        return ()
    if shown is not None:
        vectors.append(vector(shown))
    return _contrasts(options, vectors)
