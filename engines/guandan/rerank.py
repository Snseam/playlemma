"""V3 experimental endgame reranker. Inputs are always public Observations."""
from dataclasses import dataclass

from projects.guandan.cards import BOMBS, PASS, legal, power, wild
from projects.guandan.game import Observation
from .policy import _evaluate, choose
from .search import LeadSearch

FEATURES = (
    "alternative", "v2_score", "shed_fraction", "power", "bomb", "wild",
    "pass", "pass_friendly", "pass_urgent", "pass_after_exit",
    "high_against_short", "bomb_against_short", "groups_left", "one_group_left",
    "bomb_left", "last_single_power", "gives_opponent_length", "gives_partner_length",
    "single_lead", "pass_after_partner_exit",
)


def candidates(obs: Observation) -> tuple[int, ...]:
    """V2 first, then pass, best distinct alternative and a high/low contrast."""
    if not 2 <= len(obs.hand) <= 9 or len(obs.moves) < 2:
        return ()
    if any(len(m.cards) == len(obs.hand) for m in obs.moves):
        return ()
    values = _evaluate(obs, True, "net", False)
    order = sorted(range(len(values)), key=lambda i: -values[i].value)
    base = order[0]
    picks = []
    seen = set()

    def add(i):
        m = obs.moves[i]
        # V2 already scores suit-sensitive residual partitions at this size.
        key = (m.kind, m.rank, values[i].value, tuple(c // 4 for c in m.cards))
        if key not in seen:
            picks.append(i)
            seen.add(key)

    add(base)
    if obs.moves[0] == PASS:
        add(0)
    for i in order[1:]:
        if obs.moves[i] != PASS:
            n = len(picks)
            add(i)
            if len(picks) > n:
                break
    plays = [i for i in order if obs.moves[i] != PASS]
    add(max(plays, key=lambda i: obs.moves[i].strength(obs.level)))
    if len(picks) < 4:
        add(min(plays, key=lambda i: obs.moves[i].strength(obs.level)))
    return tuple(picks) if len(picks) > 1 else ()


def contrasts(obs: Observation, options: tuple[int, ...]) -> list[tuple[float, ...]]:
    """Represent each intervention relative to the V2 baseline on this turn."""
    level = obs.level
    mate = obs.seat ^ 2
    enemies = {n for s, n in enumerate(obs.counts) if n and s % 2 != obs.seat % 2}
    urgent = min(enemies, default=27) <= 3
    scores = _evaluate(obs, True, "net", False)
    search = LeadSearch(obs.hand, level)

    def vector(index):
        move = obs.moves[index]
        left = list(obs.hand)
        for c in move.cards:
            left.remove(c)
        remaining = tuple(left)
        groups = search.minimum(remaining)
        passed = move == PASS
        bomb = move.kind in BOMBS
        size = len(move.cards)
        high = 0 if passed else move.strength(level)[1] / 17
        return (
            index != options[0], scores[index].value / 100, size / len(obs.hand),
            high, bomb, move.cards.count(wild(level)),
            passed, passed and obs.leader == mate, passed and urgent,
            passed and obs.leader is not None and not obs.counts[obs.leader],
            high * urgent, bomb and urgent, groups / 5, groups == 1,
            any(m.kind in BOMBS for m in legal(remaining, level)),
            power(left[0] // 4, level) / 17 if len(left) == 1 else 0,
            size in enemies, bool(size and size == obs.counts[mate]),
            obs.target is None and size == 1, not obs.counts[mate] and passed,
        )

    base = vector(options[0])
    return [tuple(x - y for x, y in zip(vector(i), base, strict=True)) for i in options[1:]]


def fit(rows, ridge):
    """Fit paired point differences with L2-regularized least squares."""
    p = len(FEATURES)
    matrix = [[float(ridge if i == j else 0) for j in range(p + 1)] for i in range(p)]
    for x, target in rows:
        for i, a in enumerate(x):
            if not a:
                continue
            for j, b in enumerate(x):
                matrix[i][j] += a * b
            matrix[i][p] += a * target
    # The ridge term makes the normal matrix positive definite.
    for i in range(p):
        pivot = matrix[i][i]
        matrix[i] = [x / pivot for x in matrix[i]]
        for j in range(p):
            if j != i:
                factor = matrix[j][i]
                matrix[j] = [v - factor * u for v, u in zip(matrix[j], matrix[i], strict=True)]
    return tuple(row[-1] for row in matrix)


@dataclass(frozen=True, slots=True)
class Reranker:
    weights: tuple[float, ...]
    margin: float

    def predict(self, vector):
        return sum(a * b for a, b in zip(self.weights, vector, strict=True))

    def select(self, xs):
        predicted = [self.predict(x) for x in xs]
        best = max(range(len(xs)), key=predicted.__getitem__)
        return best + 1 if predicted[best] >= self.margin else 0

    def __call__(self, obs: Observation) -> int:
        options = candidates(obs)
        if not options:
            return choose(obs)
        return options[self.select(contrasts(obs, options))]
