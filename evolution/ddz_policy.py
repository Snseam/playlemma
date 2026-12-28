"""Bounded DDZ54-call-v1 residual policy. Only the referee handles full deals."""
from collections import Counter, defaultdict
from functools import cache
from random import Random
from typing import NamedTuple

from engines.doudizhu import compact, endplay, player, proof
from projects.doudizhu.rules import DECK, PASS, TRUMPS, VERSION, State, View, deal, remove, settle

try:
    import numpy as np
except ImportError:  # The teaching release can still run with the standard library.
    np = None


V41 = "ddz-v4.1-residual-1"
V1 = "ddz-v1-1"
STAGES = ("bid", *(role + "_" + part for role in ("landlord", "farmer")
                   for part in ("opening", "middle", "endgame")))
FEATURES = (
    "alternative", "native", "shed", "splits", "groups", "one_left", "reserve",
    "pass_partner", "offer_partner", "cover_partner", "pass_urgent", "feed_enemy",
    "block", "power", "bomb", "pass", "bid", "power_bid", "raise", "decline",
)
FOCUS = {
    "structure": {"shed", "splits", "groups", "one_left", "reserve"},
    "partner": {"pass_partner", "offer_partner", "cover_partner"},
    "guard": {"alternative", "pass_urgent", "feed_enemy", "block", "decline"},
    "value": {"native", "power", "bomb", "pass", "bid", "power_bid", "raise"},
}
_ZERO = (0.0,) * len(FEATURES)
_SELFPLAY = 52
_MAX_EXTERNAL = 64
_TOP_K = 4
_PLAY_GAP = .65


def baseline() -> dict:
    return dict(rules=VERSION, schema=V41, weights=list(_ZERO) * len(STAGES))


def anchor() -> dict:
    return dict(rules=VERSION, schema=V1, weights=[])


def validate(model) -> None:
    if (type(model) is not dict or model.keys() != {"rules", "schema", "weights"}
            or model["rules"] != VERSION or model["schema"] not in (V41, V1)):
        raise ValueError("unexpected DDZ54 policy schema")
    weights = model["weights"]
    size = 0 if model["schema"] == V1 else len(_ZERO) * len(STAGES)
    if (type(weights) is not list or len(weights) != size
            or any(type(w) not in (int, float) or not -20 <= w <= 20 for w in weights)):
        raise ValueError("invalid DDZ54 coefficients")


def _stage(v):
    if v.landlord is None:
        return "bid"
    role = "landlord" if v.seat == v.landlord else "farmer"
    n = len(v.hand)
    return role + "_" + ("opening" if n >= 14 else "middle" if n >= 8 else "endgame")


def _coeff(model, stage):
    start = STAGES.index(stage) * len(_ZERO)
    return model["weights"][start:start + len(_ZERO)]


@cache
def _network():
    model = compact.load()
    return (np.asarray(model["weights"]).T.copy(), np.asarray(model["bias"]),
            np.asarray(model["head"]))


def _predict(v):
    if np is None:
        return compact.predict(v)
    x = compact.features(v)
    w, bias, head = _network()
    values = (np.maximum(np.asarray(x) @ w + bias, 0.) @ head).tolist()
    # Resolve close decisions with the release's exact summation and tie order.
    top = sorted(values, reverse=True)[:_TOP_K + 1]
    if any(a - b < 1e-9 for a, b in zip(top, top[1:])):
        return [compact._score(row, compact.load()) for row in x]
    return values


def _ranked(v):
    """V4.1 first, then only close native actions. Freeze both certificate horizons."""
    if len(v.actions) == 1:
        return ((0, 0.),)
    if v.landlord is None:
        values, _ = compact.scores(v)
        scale = 1.
    elif sum(v.counts) <= 13 or any(len(m.cards) == len(v.hand) for m in v.actions):
        return ((endplay.choose(v), 0.),)
    else:
        values, scale = _predict(v), _PLAY_GAP
    order = sorted(range(len(values)), key=values.__getitem__, reverse=True)
    best = values[order[0]]
    return tuple((i, round((values[i] - best) / scale, 7)) for i in order[:_TOP_K]
                 if best - values[i] <= scale)


def _diff(x, y):
    return tuple(a - b for a, b in zip(x, y, strict=True))


def _vectors(v, ranked):
    first = ranked[0][0]
    if v.landlord is None:
        power = (player._power(v.hand) - 9) / 6

        def vector(i, gap):
            bid = v.actions[i].rank
            return (i != first, gap, *_ZERO[2:16], bid / 3, power * bid / 3,
                    bid > 0 and v.bid > 0, bid == 0)
    else:
        ranks = Counter(v.hand)
        enemies = [n for i, n in enumerate(v.counts) if not v.allies(i, v.seat)]
        mate = None if v.seat == v.landlord else 3 - v.landlord - v.seat
        friendly = mate is not None and v.leader == mate
        urgent = min(enemies) <= 3
        next_mate = mate == (v.seat + 1) % 3

        def vector(i, gap):
            m = v.actions[i]
            size = len(m.cards)
            passed = m == PASS
            high = 0 if passed else m.rank / 14
            rest = remove(v.hand, m.cards)
            counts = Counter(rest)
            splits = sum(n < ranks[r] for r, n in Counter(m.cards).items())
            groups = player.min_leads(rest) if len(v.hand) <= 8 else len(counts)
            return (
                i != first, gap, size / len(v.hand), splits, groups / 5,
                len(v.hand) <= 8 and groups == 1,
                sum(n == 4 for n in counts.values()) + bool(counts[13] and counts[14]),
                passed and friendly, next_mate and size == v.counts[mate],
                friendly and not next_mate and high, passed and urgent, size in enemies,
                high * urgent, high, m.kind in TRUMPS, passed, 0, 0, 0, 0,
            )

    rows = [vector(i, gap) for i, gap in ranked]
    return tuple(_diff(row, rows[0]) for row in rows)


def _dot(weights, x):
    return sum(a * b for a, b in zip(weights, x, strict=True))


def _gain(weights, x):
    return _dot(weights, x) - .025 * x[0] + .10 * x[1]


def _pick(weights, vectors):
    return max(range(len(vectors)), key=lambda j: _gain(weights, vectors[j]))


def _choose(v, model):
    if model["schema"] == V1:
        return player.choose(v, "v1")
    ranked = _ranked(v)
    weights = _coeff(model, _stage(v))
    if len(ranked) == 1 or not any(weights):
        return ranked[0][0]
    return ranked[_pick(weights, _vectors(v, ranked))][0]


def choose(view: View, model: dict) -> int:
    if not isinstance(view, View) or not view.actions:
        raise ValueError("non-terminal DDZ54 View required")
    validate(model)
    return _choose(view, model)


class _Window(NamedTuple):
    state: State
    stage: str
    options: tuple
    vectors: tuple
    chosen: int


def _inspect(state, parent):
    v = state.actor()
    ranked = _ranked(v)
    if len(ranked) == 1:
        return ranked[0][0], None
    stage = _stage(v)
    vectors = _vectors(v, ranked)
    options = tuple(i for i, _ in ranked)
    chosen = _pick(_coeff(parent, stage), vectors)
    return options[chosen], _Window(state, stage, options, vectors, chosen)


def _replay(record):
    if (type(record) is not dict or record.keys() != {"seed", "seat", "moves"}
            or type(record["seed"]) is not int or type(record["seat"]) is not int
            or record["seat"] not in range(3) or type(record["moves"]) is not list
            or len(record["moves"]) > 165):
        raise ValueError("invalid DDZ54 training record")
    state = deal(record["seed"])
    trajectory = []
    for action in record["moves"]:
        if state.turn is None:
            raise ValueError("moves after settlement")
        trajectory.append((state, action))
        state = state.step(action)
    if state.turn is not None:
        raise ValueError("unfinished DDZ54 training record")
    # The sign also handles draws and a win by the other farmer. Never call
    # View.allies during bidding, when it considers all three seats allied.
    scores = settle(state)["scores"]
    external = record["seat"]
    if scores[external] <= 0:
        return []
    return [(root, i) for root, i in trajectory if root.turn == external or scores[root.turn] < 0]


def _resample(v, rng):
    """Deal only what THIS actor cannot see, retaining the original public prefix."""
    if v.landlord is None:
        if v.bottom or v.counts != (17, 17, 17):
            raise ValueError("unexpected information during bidding")
        pool = list(remove(DECK, v.hand))
        rng.shuffle(pool)
        bottom = tuple(sorted(pool[34:]))
        pool = pool[:34]
        bidder = next((seat for seat, move in reversed(v.history) if move.rank), None)
        reserved = ()
    else:
        position = proof.position(v)
        reserved = position.reserved
        pool = list(remove(position.pool, reserved))
        rng.shuffle(pool)
        bottom = v.bottom
        bidder = v.landlord
    hands = []
    start = 0
    for seat, n in enumerate(v.counts):
        if seat == v.seat:
            hands.append(v.hand)
            continue
        known = reserved if seat == v.landlord else ()
        end = start + n - len(known)
        hands.append(tuple(sorted((*known, *pool[start:end]))))
        start = end
    state = State(tuple(hands), bottom, v.seat, v.history, v.bid, bidder,
                  v.landlord, v.target, v.leader)
    if start != len(pool) or state.actor() != v:
        raise ValueError("incompatible DDZ54 allocation")
    return state


def _selfplay(parent, seed, excluded, calibration):
    draws = Random(seed ^ 0x44445A54)
    sample = Random(seed ^ 0x53454C46)
    for _ in range(_SELFPLAY):
        number = draws.getrandbits(128)
        while number < 2**64 or number in excluded:
            number = draws.getrandbits(128)
        excluded.add(number)
        state = deal(number)
        pools = defaultdict(list)
        while state.turn is not None:
            action, w = _inspect(state, parent)
            if w:
                pools[w.stage].append(w)
                calibration[w.stage].append((w.vectors, w.chosen))
            state = state.step(action)
        scores = settle(state)["scores"]
        for pool in pools.values():
            w = sample.choice(pool)
            j = sample.choice([j for j in range(len(w.options)) if j != w.chosen])
            yield w, j, scores[w.state.turn]


def _finish(state, seat, parent, external, proxy):
    while state.turn is not None:
        v = state.actor()
        # A change in bidding can change partnerships. The proxy controls
        # only the original external seat, never its platform teammate.
        model = proxy if v.seat == external else parent
        state = state.step(_choose(v, model))
    return settle(state)["scores"][seat]


def _utility(score):
    # Same per-seat clipping and draw credit as the DDZ acceptance games.
    return max(-12, min(12, score)), .5 if score == 0 else int(score > 0)


def _label(w, j, parent, rng, *, reference=None, external=None, proxy=None):
    """One observed allocation and two public resamples give ONE paired label."""
    v = w.state.actor()
    net = win = 0
    for k in range(3):
        root = _resample(v, rng) if k else w.state
        left = reference if k == 0 else None
        if left is None:
            left = _finish(root.step(w.options[w.chosen]), v.seat, parent, external, proxy)
        right = _finish(root.step(w.options[j]), v.seat, parent, external, proxy)
        a, b = _utility(left), _utility(right)
        net += b[0] - a[0]
        win += b[1] - a[1]
    return _diff(w.vectors[j], w.vectors[w.chosen]), net / 3, win / 3


def _imitate(w, action, pairs):
    if action not in w.options:
        return None
    shown = w.options.index(action)
    for j, vector in enumerate(w.vectors):
        if j != shown:
            pairs.append((_diff(w.vectors[shown], vector), 1.))
    if shown == w.chosen:
        return "agree"
    v = w.state.actor()
    m = v.actions[action]
    if v.landlord is None:
        return "bid"
    if m == PASS:
        return "pass"
    if m.kind in TRUMPS:
        return "bomb"
    return "take" if v.actions[w.options[w.chosen]] == PASS else "other_play"


def _critical(pool, proxy, rng):
    def options():
        for w in pool:
            style = _choose(w.state.actor(), proxy)
            for j, action in enumerate(w.options):
                if j != w.chosen:
                    changed = sum(a != b for a, b in zip(w.vectors[j][3:13], w.vectors[w.chosen][3:13]))
                    yield (action == style, changed, rng.random()), w, j

    _, w, j = max(options(), key=lambda row: row[0])
    return w, j


def _regress(rows, prior, ridge, focus=None):
    """Solve positive definite paired ridge equations for the selected columns."""
    cols = [i for i, feature in enumerate(FEATURES) if not focus or feature in FOCUS[focus]]
    n = len(cols)
    matrix = [[ridge if i == j else 0. for j in range(n + 1)] for i in range(n)]
    for x, target in rows:
        error = target - _dot(prior, x)
        for i, a in enumerate(cols):
            if x[a]:
                for j, b in enumerate(cols):
                    matrix[i][j] += x[a] * x[b]
                matrix[i][-1] += x[a] * error
    for i in range(n):
        pivot = matrix[i][i]
        matrix[i] = [v / pivot for v in matrix[i]]
        for j in range(n):
            if i != j:
                factor = matrix[j][i]
                matrix[j] = [a - factor * b for a, b in zip(matrix[j], matrix[i], strict=True)]
    result = list(prior)
    for i, col in enumerate(cols):
        result[col] = round(max(-20., min(20., prior[col] + matrix[i][-1])), 10)
    return result


def _calibrate(prior, weights, menus, percent):
    budget = len(menus) * percent // 100
    if not budget:
        return list(prior)
    # Raise only the common alternative cost. Check actual picks again, since
    # a previously promoted parent may already override the native action.
    gains = sorted((max(_gain(weights, x) for x in xs[1:])
                    for xs, old in menus if old == 0), reverse=True)
    if len(gains) > budget and gains[budget] > 0:
        weights[0] = max(-20., round(weights[0] - gains[budget] - 1e-9, 10))
    for _ in range(9):
        changes = sum(_pick(weights, xs) != old for xs, old in menus)
        if changes <= budget:
            return weights if changes else list(prior)
        weights = [round((a + b) / 2, 10) for a, b in zip(weights, prior, strict=True)]
    return list(prior)


def _proposals(parent, labels, calibration, scope):
    specs = [("net", 24., 0., 1, None), ("net_win", 16., 3., 2, None)]
    if scope:
        specs.append(("focused", 24., 0., 1, scope))
    seen = {tuple(old for stage in STAGES for _, old in calibration[stage])}
    models, accepted = [], []
    for objective, ridge, bonus, percent, focus in specs:
        coefficients, signature, changes = [], [], {}
        for stage in STAGES:
            prior = _coeff(parent, stage)
            weights = list(prior)
            rows = [(x, net + bonus * win) for x, net, win in labels[stage]]
            if any(y for _, y in rows):
                weights = _regress(rows, prior, ridge, focus)
                weights[0] = min(0., weights[0])
                weights[1] = max(0., weights[1])
                weights = _calibrate(prior, weights, calibration[stage], percent)
            coefficients.extend(weights)
            choices = [_pick(weights, xs) for xs, _ in calibration[stage]]
            changes[stage] = sum(j != old for j, (_, old) in zip(choices, calibration[stage], strict=True))
            signature.extend(choices)
        if tuple(signature) not in seen:
            seen.add(tuple(signature))
            models.append(dict(parent, weights=coefficients))
            accepted.append(dict(objective=objective, cap_percent=percent, changes=changes))
    return models, accepted


def fit(parent: dict, examples: list[dict], seed: int, *, scope=None) -> tuple[list[dict], dict, dict]:
    """Train on independent deals and verified, single-external-seat natural completions."""
    validate(parent)
    if (parent["schema"] != V41 or type(seed) is not int or type(examples) is not list
            or len(examples) > _MAX_EXTERNAL
            or scope is not None and (type(scope) is not str or scope not in FOCUS)):
        raise ValueError("invalid DDZ54 training request")
    stages = {
        stage: dict(selfplay_positions=0, external_positions=0, external_proxy_disagreements=0,
                    opponent_decisions=0, proxy_pairs=0, proxy_changes=0,
                    candidate_changes=[], candidate_disagreements=0)
        for stage in STAGES
    }
    divergences = dict.fromkeys(("agree", "bid", "pass", "take", "bomb", "other_play"), 0)
    imitation = {stage: [] for stage in STAGES}
    calibration = {stage: [] for stage in STAGES}
    labels = {stage: [] for stage in STAGES}
    excluded, pools = set(), []
    losses = 0
    for record in examples:
        trajectory = _replay(record)
        excluded.add(abs(record["seed"]))
        if not trajectory:
            continue
        losses += 1
        by_stage = defaultdict(list)
        for state, action in trajectory:
            _, w = _inspect(state, parent)
            if not w:
                continue
            if state.turn == record["seat"]:
                if key := _imitate(w, action, imitation[w.stage]):
                    divergences[key] += 1
                    stages[w.stage]["opponent_decisions"] += 1
            else:
                by_stage[w.stage].append(w)
        pools.extend((record["seat"], pool) for pool in by_stage.values())

    proxy = anchor()
    if any(imitation.values()):
        proxy = dict(parent, weights=[v for stage in STAGES
                                      for v in _regress(imitation[stage], _ZERO, 4.)])
    rng = Random(seed ^ 0x574F524C44)
    sample = Random(seed ^ 0x4C4F5353)
    windows = []
    for w, j, score in _selfplay(parent, seed, excluded, calibration):
        labels[w.stage].append(_label(w, j, parent, rng, reference=score))
        windows.append(w)
    n_self = len(windows)
    better = flips = 0
    for seat, pool in pools:
        w, j = _critical(pool, proxy, sample)
        row = _label(w, j, parent, rng, external=seat, proxy=proxy)
        labels[w.stage].append(row)
        windows.append(w)
        better += row[1] > 0
        flips += row[2] > 0

    candidates, accepted = _proposals(parent, labels, calibration, scope)
    for stage, counts in stages.items():
        counts["calibration_positions"] = len(calibration[stage])
        counts["proxy_pairs"] = len(imitation[stage])
        counts["candidate_changes"] = [0] * len(candidates)
    for i, w in enumerate(windows):
        counts = stages[w.stage]
        style_changed = _choose(w.state.actor(), proxy) != w.options[w.chosen]
        counts["proxy_changes"] += style_changed
        if i < n_self:
            counts["selfplay_positions"] += 1
        else:
            counts["external_positions"] += 1
            counts["external_proxy_disagreements"] += style_changed
        picks = [_pick(_coeff(model, w.stage), w.vectors) for model in candidates]
        for k, j in enumerate(picks):
            counts["candidate_changes"][k] += j != w.chosen
        counts["candidate_disagreements"] += len(set(picks)) > 1
    rows = [row for group in labels.values() for row in group]
    stats = dict(
        label_worlds=3, external_games=len(examples), external_losses=losses,
        external_positions=len(pools), external_pairs=len(pools),
        external_better_net=better, external_win_flips=flips,
        opponent_decisions=sum(divergences.values()), divergences=divergences,
        proxy_source="external_losses" if any(imitation.values()) else "v1",
        proxy_pairs=sum(map(len, imitation.values())),
        selfplay_games=_SELFPLAY, selfplay_positions=n_self, selfplay_pairs=n_self,
        net_changes=sum(net != 0 for _, net, _ in rows),
        winner_changes=sum(win != 0 for _, _, win in rows),
        calibration=accepted,
        candidate_changes=[sum(c["candidate_changes"][k] for c in stages.values())
                           for k in range(len(candidates))],
        candidate_disagreements=sum(c["candidate_disagreements"] for c in stages.values()),
        stages=stages,
    )
    return candidates, stats, proxy
