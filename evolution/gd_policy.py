"""Bounded, deterministic GD108-v1 training. Only the referee handles State.

Callers supply consent-filtered, unmixed, naturally completed external games.
Their team is the platform side. No archive or gate deals are read. Registered
native bases load only their pinned inference artifacts.
"""

from collections import defaultdict
from itertools import takewhile
from random import Random
from typing import NamedTuple

from engines.guandan import policy, rerank, stage, tempo, tempo_bounded
from engines.guandan.endgame import unseen
from projects.guandan.cards import BOMBS, PASS
from projects.guandan.game import RULES, Observation, State, deal
from . import gd_native

_SCHEMA = "gd-rerank-1"
TEMPO = "gd-tempo-1"
BOUNDED = "gd-tempo-bounded-1"
_BASES = {_SCHEMA: policy.choose, TEMPO: tempo.choose, BOUNDED: tempo_bounded.choose,
          **gd_native.BASES}
_STAGES = {"gd-all-stage-1:" + name: name for name in _BASES}
_PHASED = {"gd-phased-1:" + name: name for name in _BASES}
_NATIVE = {"gd-native-residual-1:" + name: name for name in gd_native.BASES}
_PHASED.update(_NATIVE)
_ZERO = (0.0,) * len(rerank.FEATURES)
_LEVELS = tuple(range(2, 15)) * 2


def base_schema(schema):
    return _PHASED.get(schema, _STAGES.get(schema, schema))


def stage_schema(schema):
    return "gd-all-stage-1:" + base_schema(schema)


def phased_schema(schema):
    return "gd-phased-1:" + base_schema(schema)


def training_schema(model):
    """Do not reinterpret nonzero historical coefficients in a different feature space."""
    schema = model["schema"]
    base = base_schema(schema)
    if schema in _NATIVE or (base in gd_native.BASES and not any(model["weights"])):
        return "gd-native-residual-1:" + base
    return phased_schema(schema)


def _coeff(model, phase):
    """Read a phase without changing the meaning of any existing snapshot."""
    schema = model["schema"]
    if schema in _PHASED:
        start = stage.NAMES.index(phase) * len(_ZERO)
        return model["weights"][start:start + len(_ZERO)]
    if schema not in _STAGES and phase != "endgame":
        return _ZERO
    return model["weights"]


def baseline() -> dict:
    """The original standard/net V2, including its first-index tie break."""
    return dict(rules=RULES, schema=_SCHEMA, weights=list(_ZERO))


def challenger(bounded=False):
    """Existing in-repo V5. No external weights and no exemption from the gate."""
    return dict(baseline(), schema=BOUNDED if bounded else TEMPO)


def validate(model) -> None:
    if (
        type(model) is not dict
        or model.keys() != {"rules", "schema", "weights"}
        or model["rules"] != RULES
        or not isinstance(model["schema"], str)
        or base_schema(model["schema"]) not in _BASES
    ):
        raise ValueError("unexpected GD108 policy schema")
    weights = model["weights"]
    if (
        type(weights) is not list
        or len(weights) != len(_ZERO) * (len(stage.NAMES) if model["schema"] in _PHASED else 1)
        or any(type(w) not in (float, int) or not -20 <= w <= 20 for w in weights)
    ):
        raise ValueError("invalid GD108 coefficients")


def _dot(weights, x):
    return sum(a * b for a, b in zip(weights, x, strict=True))


def _diff(x, y):
    return tuple(a - b for a, b in zip(x, y, strict=True))


def _pick(weights, vectors):
    # The registered base is row zero. It wins all ties with alternatives.
    return max(range(len(vectors)), key=lambda j: _dot(weights, vectors[j]))


def _menu(obs, schema, shown=None):
    # The referee still plays for third place after teammates finish 1-2.
    # Their +3 is already fixed, so there is no decision left to optimize.
    if len(obs.order) == 2 and (obs.order[0] ^ 2) == obs.order[1]:
        return ()
    base = base_schema(schema)
    if schema in _NATIVE:
        if len(obs.moves) < 2 or any(len(m.cards) == len(obs.hand) for m in obs.moves):
            return ()
        return stage.native_menu(obs, gd_native.ranked(base, obs), shown)
    if len(obs.hand) > 9:
        return stage.menu(obs, _BASES[base], shown) if schema != base else ()
    # Frozen 2–9-card menus and feature order, including the original V2 ties.
    options = rerank.candidates(obs)
    if not options:
        return ()
    if base != _SCHEMA:
        options = tuple(dict.fromkeys((_BASES[base](obs), *options)))
    observed = options if shown is None else (*options, shown)
    return options, (_ZERO, *rerank.contrasts(obs, observed))


def choose(obs: Observation, model: dict) -> int:
    if not isinstance(obs, Observation) or not obs.moves:
        raise ValueError("non-terminal GD108 Observation required")
    validate(model)
    weights = _coeff(model, stage.name(obs))
    if any(weights) and (menu := _menu(obs, model["schema"])):
        options, vectors = menu
        return options[_pick(weights, vectors)]
    return _BASES[base_schema(model["schema"])](obs)


def _regress(rows, prior, ridge):
    """Paired ridge regression penalizing distance to the previous generation."""
    delta = rerank.fit(((x, y - _dot(prior, x)) for x, y in rows), ridge)
    return [round(max(-20.0, min(20.0, w + d)), 10) for w, d in zip(prior, delta, strict=True)]


def _replay(row):
    if (
        type(row) is not dict
        or row.keys() != {"seed", "level", "team", "moves"}
        or any(type(row[k]) is not int for k in ("seed", "level", "team"))
        or row["team"] not in (0, 1)
        or type(row["moves"]) is not list
    ):
        raise ValueError("invalid GD108 training record")
    state = deal(row["seed"], row["level"])
    trajectory = []
    for action in row["moves"]:
        if state.turn is None:
            raise ValueError("moves after settlement")
        trajectory.append((state, action))
        state = state.play(action)
    if state.turn is not None:
        raise ValueError("unfinished GD108 training record")
    return trajectory if state.scores[row["team"]] < 0 else []


def _incumbent(obs, parent, vectors):
    return _pick(_coeff(parent, stage.name(obs)), vectors)


def _imitate(obs, action, parent, rows):
    menu = _menu(obs, training_schema(parent), action)
    if not menu:
        return None
    options, observed = menu
    # Never let the demonstration expand the actual choice set.
    vectors, shown = observed[:-1], observed[-1]
    # Ignore interchangeable suit choices, including the 'alternative' bias.
    shown = next((x for x in vectors if x[1:] == shown[1:]), shown)
    for x in vectors:
        if x[1:] != shown[1:]:
            rows.append((_diff(shown, x), 1.0))
    predicted = _incumbent(obs, parent, vectors)
    if vectors[predicted][1:] == shown[1:]:
        return "agree"
    if obs.moves[action] == PASS:
        return "pass"
    if obs.moves[options[predicted]] == PASS:
        return "take"
    return "bomb" if obs.moves[action].kind in BOMBS else "other_play"


class _Window(NamedTuple):
    state: object
    phase: str
    options: tuple
    vectors: tuple
    chosen: int


def _window(state, obs, parent):
    if menu := _menu(obs, training_schema(parent)):
        options, vectors = menu
        return _Window(state, stage.name(obs), options, vectors, _incumbent(obs, parent, vectors))


def _alternatives(w):
    # A change in the intervention intercept alone is not a tactical choice.
    return [j for j, x in enumerate(w.vectors) if x[1:] != w.vectors[w.chosen][1:]]


def _training_levels(parent):
    # The network confidence filter leaves fewer eligible decisions, especially late.
    return _LEVELS * 2 if training_schema(parent) in _NATIVE else _LEVELS


def _selfplay(parent, seed, excluded, calibration):
    """Up to one decision per team and phase, with one counterfactual each."""
    deals = Random(seed ^ 0x47443108)
    sample = Random(seed ^ 0x53454C46)
    for level in _training_levels(parent):
        number = deals.getrandbits(128)
        # Stay outside the arena's 62-bit reservation space and reject
        # collisions with any supplied external seeds, including their aliases.
        while number < 2**64 or number in excluded:
            number = deals.getrandbits(128)
        excluded.add(number)
        state = deal(number, level)
        pools = defaultdict(list)
        while state.turn is not None:
            obs = state.observe()
            if w := _window(state, obs, parent):
                calibration[w.phase].append((w.vectors, w.chosen))
                if _alternatives(w):
                    pools[w.phase, obs.seat % 2].append(w)
                action = w.options[w.chosen]
            else:
                action = _BASES[base_schema(parent["schema"])](obs)
            state = state.play(action)
        for (_, team), pool in pools.items():
            w = sample.choice(pool)
            yield w, sample.choice(_alternatives(w)), state.scores[team]


_TACTICS = tuple(rerank.FEATURES.index(key) for key in (
    "pass_friendly", "pass_urgent", "pass_after_exit", "gives_partner_length",
    "gives_opponent_length", "bomb", "bomb_left", "groups_left", "wild", "pass",
))


def _critical(pool, proxy, sample):
    """Prefer style disagreements, then contrasts affecting control or structure."""
    def alternatives():
        for w in pool:
            style = _pick(_coeff(proxy, w.phase), w.vectors)
            origin = w.vectors[w.chosen]
            for j in _alternatives(w):
                changed = sum(origin[i] != w.vectors[j][i] for i in _TACTICS)
                yield (style == j, changed, sample.random()), w, j

    _, w, j = max(alternatives(), key=lambda item: item[0])
    return w, j, None


def _finish(state, team, parent, opponent):
    while state.turn is not None:
        obs = state.observe()
        model = parent if obs.seat % 2 == team else opponent
        state = state.play(choose(obs, model))
    return state.scores[team]


def _resample(obs, rng):
    """One training-only allocation with the same public history and actor's hand."""
    if obs.tribute or obs.resisted:
        raise ValueError("resampling requires an independent GD108 deal")
    pool = list(unseen(obs))
    rng.shuffle(pool)
    hands, start = [], 0
    for seat, count in enumerate(obs.counts):
        if seat == obs.seat:
            hands.append(obs.hand)
        else:
            hands.append(tuple(sorted(pool[start:start + count])))
            start += count
    passes = sum(1 for _ in takewhile(lambda h: h[1] == PASS, reversed(obs.history))) if obs.target else 0
    root = State(tuple(hands), obs.seat, obs.level, (obs.level, obs.level),
                 obs.target, obs.leader, passes, obs.order, obs.history)
    if start != len(pool) or root.observe() != obs:
        raise ValueError("resampled deal changed the public observation")
    return root


def _label(w, j, reference, parent, opponent, rng=None):
    team = w.state.turn % 2
    # External actual outcomes have different continuations. Simulate BOTH
    # branches under the same policies. Self-play can reuse its factual score.
    if reference is None:
        reference = _finish(w.state.play(w.options[w.chosen]), team, parent, opponent)
    score = _finish(w.state.play(w.options[j]), team, parent, opponent)
    net, win = score - reference, int(score > 0) - int(reference > 0)
    if rng is not None:
        # Never feed an allocation to a policy. Play both branches on the same
        # allocation and reduce the three paired differences to ONE label.
        obs = w.state.observe()
        for _ in range(2):
            root = _resample(obs, rng)
            left = _finish(root.play(w.options[w.chosen]), team, parent, opponent)
            right = _finish(root.play(w.options[j]), team, parent, opponent)
            net += right - left
            win += int(right > 0) - int(left > 0)
        net, win = net / 3, win / 3
    return _diff(w.vectors[j], w.vectors[w.chosen]), net, win


def _calibrate(prior, weights, menus, percent):
    """Charge for departing from the base, then check actual changes vs the parent."""
    budget = len(menus) * percent // 100
    if not budget:
        return list(prior)
    # On these menus the incumbent took row zero. All alternatives have
    # intercept 1. Raising their cost preserves the ranking among them.
    gains = sorted((max(_dot(weights, x) for x in xs[1:])
                    for xs, chosen in menus if chosen == 0), reverse=True)
    if len(gains) > budget and gains[budget] > 0:
        weights[0] = max(-20., round(weights[0] - gains[budget] - 1e-9, 10))
    # A fitted parent may itself override the base. Count losses of these
    # decisions too, and shrink toward the parent if the quantile is insufficient.
    for _ in range(9):
        changes = sum(_pick(weights, xs) != chosen for xs, chosen in menus)
        if changes <= budget:
            return weights if changes else list(prior)
        weights = [round((a + b) / 2, 10) for a, b in zip(weights, prior, strict=True)]
    return list(prior)


def _proposals(parent, rows, calibration, scope):
    """Only retain distinct interventions observed during self-play."""
    schema = training_schema(parent)
    native = schema in _NATIVE
    specs = [("net", 10., 0., 1, None), ("net_win", 4., 3., 2, None)]
    if scope:
        specs.append(("focused", 10., 0., 1, scope))
    models, accepted = [], []
    seen = {tuple(chosen for phase in stage.NAMES for _, chosen in calibration[phase])}
    for objective, ridge, bonus, percent, focus in specs:
        coefficients, signature, changes = [], [], {}
        for phase in stage.NAMES:
            prior = _coeff(parent, phase)
            weights = list(prior)
            if any(net or win for _, net, win in rows[phase]):
                target = ((x, net + bonus * win) for x, net, win in rows[phase])
                weights = _regress(target, prior, 2 * ridge if native else ridge)
                if focus:
                    weights = [w if name in focus else old for name, w, old in
                               zip(rerank.FEATURES, weights, prior, strict=True)]
                if native:
                    # Require positive residual evidence over the native gap and
                    # a small fixed cost. Never reward an inferior network score.
                    weights[0] = min(-.025, weights[0])
                    weights[1] = max(.25, weights[1])
                # Apply the same calibration AFTER masking any research features.
                weights = _calibrate(prior, weights, calibration[phase], percent)
            coefficients.extend(weights)
            choices = [_pick(weights, xs) for xs, _ in calibration[phase]]
            changes[phase] = sum(j != old for j, (_, old) in zip(choices, calibration[phase], strict=True))
            signature.extend(choices)
        if tuple(signature) not in seen:
            seen.add(tuple(signature))
            models.append(dict(parent, schema=schema, weights=coefficients))
            accepted.append(dict(objective=objective, cap_percent=percent, changes=changes))
    return models, accepted


def fit(parent: dict, examples: list[dict], seed: int, *, scope=None) -> tuple[list[dict], dict, dict]:
    """Fit phase-specific interventions and a style proxy without consulting gate deals."""
    validate(parent)
    if type(seed) is not int or type(examples) is not list:
        raise ValueError("expected an integer seed and a list of GD108 records")
    sample = Random(seed ^ 0x4C4F5353)
    divergences = dict.fromkeys(("agree", "pass", "take", "bomb", "other_play"), 0)
    stages = {
        phase: dict(selfplay_positions=0, external_positions=0, external_proxy_disagreements=0,
                    opponent_decisions=0, proxy_pairs=0, proxy_changes=0,
                    candidate_changes=[], candidate_disagreements=0)
        for phase in stage.NAMES
    }
    excluded, pools = set(), []
    imitation = {phase: [] for phase in stage.NAMES}
    calibration = {phase: [] for phase in stage.NAMES}

    def imitate(obs, action):
        phase = stage.name(obs)
        before = len(imitation[phase])
        key = _imitate(obs, action, parent, imitation[phase])
        stages[phase]["proxy_pairs"] += len(imitation[phase]) - before
        return key

    losses = 0
    for record in examples:
        trajectory = _replay(record)
        excluded.add(abs(record["seed"]))  # Python Random aliases +/- integer seeds.
        if not trajectory:
            continue
        losses += 1
        by_stage = defaultdict(list)
        for state, action in trajectory:
            obs = state.observe()
            if obs.seat % 2 != record["team"]:
                if key := imitate(obs, action):
                    divergences[key] += 1
                    stages[stage.name(obs)]["opponent_decisions"] += 1
            elif (w := _window(state, obs, parent)) and _alternatives(w):
                by_stage[w.phase].append(w)
        pools.extend(by_stage.values())

    internal = list(_selfplay(parent, seed, excluded, calibration))
    schema = training_schema(parent)
    native = schema in _NATIVE
    source = "external_losses"
    if not any(imitation.values()):
        source = "selfplay_greedy"
        style = policy.greedy
        if native:
            source = gd_native.V9 if base_schema(schema) == gd_native.V10 else gd_native.V10
            style = _BASES[source]
        for w, _, _ in internal:
            obs = w.state.observe()
            imitate(obs, style(obs))
    proxy = dict(parent, schema=schema,
                 weights=[x for phase in stage.NAMES for x in _regress(imitation[phase], _ZERO, 4.)])
    external = [_critical(pool, proxy, sample) for pool in pools]
    windows = [w for w, _, _ in internal + external]
    worlds = Random(seed ^ 0x574F524C44) if native else None
    rows = [_label(w, j, score, parent, parent, worlds) for w, j, score in internal]
    n_self = len(rows)
    rows.extend(_label(w, j, score, parent, proxy, worlds) for w, j, score in external)
    by_phase = {phase: [] for phase in stage.NAMES}
    for w, label in zip(windows, rows, strict=True):
        by_phase[w.phase].append(label)
    candidates, accepted = _proposals(parent, by_phase, calibration, scope)
    for phase, counts in stages.items():
        counts["calibration_positions"] = len(calibration[phase])
        counts["candidate_changes"] = [0] * len(candidates)
    for i, w in enumerate(windows):
        counts = stages[w.phase]
        style = _pick(_coeff(proxy, w.phase), w.vectors)
        counts["proxy_changes"] += style != w.chosen
        if i < n_self:
            counts["selfplay_positions"] += 1
        else:
            counts["external_positions"] += 1
            counts["external_proxy_disagreements"] += style != w.chosen
        picks = [_pick(_coeff(model, w.phase), w.vectors) for model in candidates]
        for k, action in enumerate(picks):
            counts["candidate_changes"][k] += action != w.chosen
        counts["candidate_disagreements"] += len(set(picks)) > 1
    stats = dict(
        label_worlds=3 if native else 1,
        external_games=len(examples),
        external_losses=losses,
        external_positions=len(external),
        external_pairs=len(rows) - n_self,
        external_better_net=sum(net > 0 for _, net, _ in rows[n_self:]),
        external_win_flips=sum(win > 0 for _, _, win in rows[n_self:]),
        opponent_decisions=sum(divergences.values()),
        divergences=divergences,
        proxy_source=source,
        proxy_pairs=sum(map(len, imitation.values())),
        selfplay_games=len(_training_levels(parent)),
        selfplay_positions=len(internal),
        selfplay_pairs=n_self,
        net_changes=sum(net != 0 for _, net, _ in rows),
        winner_changes=sum(win != 0 for _, _, win in rows),
        calibration=accepted,
        candidate_changes=[sum(c["candidate_changes"][k] for c in stages.values())
                           for k in range(len(candidates))],
        candidate_disagreements=sum(c["candidate_disagreements"] for c in stages.values()),
        stages=stages,
    )
    return candidates, stats, proxy
