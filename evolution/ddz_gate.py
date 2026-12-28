"""DDZ54-call-v1 whole-deal evaluation and stateless promotion checks.

The coordinator freezes models, independent batches, anchors and attempt IDs.
Only the referee sees complete hands. Reports contain no seeds or actions.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
from functools import partial
from math import exp, isfinite, log, log1p
from multiprocessing import get_context
from random import Random
from time import perf_counter_ns

from projects.doudizhu.rules import VERSION, deal, settle
from . import ddz_policy, store

FINAL_BATCH = 512
ANCHOR_BATCH = 128
CLIP = 12
LIMITS_MS = {"mean": 25., "p95": 100., "p99": 500.}
_BATCH_MIN = {"delta_net": 0., "delta_win": -.02, "delta_raw_net": 0.}
_ANCHOR_MIN = {"delta_net": -.10, "delta_win": -.05, "delta_raw_net": 0.}
_ARMS = ("candidate", "incumbent")
_ROLES = (*_ARMS, "opponent")
_METRICS = {prefix + name: scale for prefix in ("", "incumbent_", "delta_")
            for name, scale in (("win", 6), ("net", 3), ("raw_net", 3))}
_DRAWS = 4000
_BETS = (.1, .25, .5, .75, .9, .99)
# Loose envelope: 13 rank bombs, one rocket and a spring.
_UNITS = {bid << power for bid in (1, 2, 3) for power in range(16)}


def _play(initial, players):
    state = initial
    times = ([], [], [])
    actions = []
    while state.turn is not None:
        view = state.actor()
        model = players[view.seat]
        start = perf_counter_ns()
        action = ddz_policy.choose(view, model)
        times[view.seat].append(perf_counter_ns() - start)
        state = state.step(action)
        actions.append(action)
    scores = settle(state)["scores"]
    trace = store.digest([initial.hands, initial.bottom, initial.turn, actions, state.landlord, scores])
    return scores, state.landlord, trace, times


def _paired(models, ids, item):
    identity, initial = item
    times = {role: [] for role in _ROLES}
    row = dict(id=identity, landlords={})
    cache, traces = {}, []
    for arm in _ARMS:
        row[arm] = []
        row["landlords"][arm] = []
        for seat in range(3):
            roles = tuple(arm if i == seat else "opponent" for i in range(3))
            # Only identical ordered lineups on this very deal share a game.
            key = tuple(ids[r] for r in roles)
            if key not in cache:
                cache[key] = _play(initial, tuple(models[r] for r in roles))
            scores, landlord, trace, samples = cache[key]
            row[arm].append(scores[seat])
            row["landlords"][arm].append(landlord)
            traces.append(trace)
            for role, steps in zip(roles, samples, strict=True):
                times[role].extend(steps)
    if ids != {r: store.digest(m) for r, m in models.items()}:
        raise ValueError("policy modified a frozen model")
    row["trace"] = store.digest(traces)
    return row, len(cache), times


def _clip(score):
    return max(-CLIP, min(CLIP, score))


def _values(row):
    # Integer numerators keep ties and non-regression checks exact. Divide
    # win points by six and score totals by three *after* pairing the arms.
    def totals(scores):
        return (sum(1 + (s > 0) - (s < 0) for s in scores), sum(map(_clip, scores)), sum(scores))

    a, b = (totals(row[r]) for r in _ARMS)
    return (*a, *b, *(x - y for x, y in zip(a, b, strict=True)))


def _summary(values):
    """Paired percentile bootstrap with one common draw of whole deals per replicate."""
    n = len(values)
    if all(v == values[0] for v in values):
        return {key: dict(mean=x / scale, ci95=[x / scale] * 2)
                for (key, scale), x in zip(_METRICS.items(), values[0], strict=True)}
    rng = Random(12341)
    samples = [[] for _ in _METRICS]
    for _ in range(_DRAWS):
        for dest, column in zip(samples, zip(*rng.choices(values, k=n)), strict=True):
            dest.append(sum(column))
    result = {}
    k = _DRAWS // 40
    for (key, scale), column, draws in zip(_METRICS.items(), zip(*values), samples, strict=True):
        draws.sort()
        denom = scale * n
        result[key] = dict(mean=sum(column) / denom, ci95=[draws[k] / denom, draws[-k-1] / denom])
    return result


def _statistics(rows):
    stats = _summary([_values(row) for row in rows])
    stats["roles"] = {}
    for arm, prefix in zip(_ARMS, ("", "incumbent_"), strict=True):
        groups = {"landlord": [], "farmer": []}
        draws = 0
        for row in rows:
            for seat, score in enumerate(row[arm]):
                landlord = row["landlords"][arm][seat]
                if landlord is None:
                    draws += 1
                else:
                    groups["landlord" if seat == landlord else "farmer"].append(score)
        stats[prefix + "draws"] = draws
        stats["roles"][arm] = {}
        for role, scores in groups.items():
            n, wins = len(scores), sum(s > 0 for s in scores)
            stats["roles"][arm][role] = dict(
                games=n, wins=wins, win=wins / n if n else None, raw_total=sum(scores),
                raw_net=sum(scores) / n if n else None, net=sum(map(_clip, scores)) / n if n else None,
            )
    return stats


def _latency(samples):
    xs = sorted(samples)
    n = len(xs)
    return dict(mean=sum(xs) / n / 1e6, p95=xs[(95 * n - 1) // 100] / 1e6,
                p99=xs[(99 * n - 1) // 100] / 1e6)


def evaluate(candidate: dict, incumbent: dict, opponent: dict, deals: list[int],
             *, workers: int = 1) -> dict:
    """Play each model in each seat against the same two opponents, including bidding."""
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    if not isinstance(deals, list) or not deals or any(type(s) is not int for s in deals):
        raise ValueError("expected a nonempty list of integer seeds")
    models = deepcopy(dict(candidate=candidate, incumbent=incumbent, opponent=opponent))
    for model in models.values():
        ddz_policy.validate(model)
    ids = {role: store.digest(model) for role, model in models.items()}
    schedule = {}
    for seed in deals:
        initial = deal(seed)
        # Three sorted hands determine the bottom, independent of seats and opener.
        identity = store.digest(sorted(initial.hands))
        if identity in schedule:
            raise ValueError("duplicate initial deal")
        schedule[identity] = initial

    play = partial(_paired, models, ids)
    times = {role: [] for role in _ROLES}
    rows = []
    played = 0
    with (ProcessPoolExecutor(max_workers=min(workers, len(schedule)), mp_context=get_context("spawn"))
          if workers > 1 else nullcontext()) as pool:
        results = map(play, schedule.items()) if pool is None else pool.map(play, schedule.items())
        for row, games, samples in results:
            rows.append(row)
            played += games
            for role in _ROLES:
                times[role].extend(samples[role])
    result = dict(rules=VERSION, models=ids, deals=len(rows), games_per_arm=3 * len(rows),
                  played_games=played, decisions={role: len(v) for role, v in times.items()},
                  rows=rows, **_statistics(rows))
    result["digest"] = store.digest(result)
    result["latency_ms"] = {role: _latency(v) for role, v in times.items()}
    return result


def _receipt(report):
    return store.digest({k: v for k, v in report.items() if k not in ("digest", "latency_ms")})


def same_result(a: dict, b: dict) -> bool:
    """Check independent replay, ignoring only the actual wall-clock samples."""
    try:
        return a["digest"] == b["digest"] == _receipt(a) == _receipt(b)
    except (KeyError, TypeError, ValueError, OverflowError):
        return False


def _fingerprint(value):
    return (isinstance(value, str) and len(value) == 64
            and all(c in "0123456789abcdef" for c in value))


def _check_arm(row, arm, self_play):
    scores, landlords = row[arm], row["landlords"][arm]
    if any(not isinstance(xs, list) or len(xs) != 3 for xs in (scores, landlords)):
        raise ValueError("incomplete seat rotation")
    for seat, (score, landlord) in enumerate(zip(scores, landlords, strict=True)):
        if type(score) is not int:
            raise ValueError("expected integer scores")
        if landlord is None:
            if score != 0:
                raise ValueError("nonzero draw")
            continue
        if type(landlord) is not int or landlord not in range(3):
            raise ValueError("invalid landlord")
        factor = 2 if seat == landlord else 1
        if score % factor or abs(score) // factor not in _UNITS:
            raise ValueError("invalid bid or multiplier")
    # An all-identical lineup yields three views of ONE settlement.
    if self_play:
        landlord = landlords[0]
        if len(set(landlords)) != 1 or sum(scores) != 0 or (
                landlord is not None and scores[(landlord + 1) % 3] != scores[(landlord + 2) % 3]):
            raise ValueError(f"inconsistent {arm} self-play")


def _validate(report, anchor):
    """Verify structural invariants and rebuild every statistic used for promotion."""
    if report["rules"] != "DDZ54-call-v1" or report["rules"] != VERSION:
        raise ValueError("wrong rules")
    ids = report["models"]
    if (not isinstance(ids, dict) or set(ids) != set(_ROLES)
            or not all(_fingerprint(x) for x in ids.values())):
        raise ValueError("invalid model identities")
    if ids["candidate"] == ids["incumbent"]:
        raise ValueError("candidate equals incumbent")
    if anchor is None and ids["opponent"] != ids["incumbent"]:
        raise ValueError("opponent must be the frozen incumbent")
    if anchor is not None and (ids["opponent"] != anchor or anchor == ids["incumbent"]):
        raise ValueError("expected a frozen anchor distinct from the incumbent")
    n = FINAL_BATCH if anchor is None else ANCHOR_BATCH
    rows = report["rows"]
    if (not isinstance(rows, list) or len(rows) != n or type(report["deals"]) is not int
            or report["deals"] != n):
        raise ValueError(f"expected exactly {n} complete deals")
    played = (4 if ids["opponent"] in (ids["candidate"], ids["incumbent"]) else 6) * n
    if (type(report["games_per_arm"]) is not int or report["games_per_arm"] != 3 * n
            or type(report["played_games"]) is not int or report["played_games"] != played):
        raise ValueError("incomplete seat rotation")
    seen = set()
    for row in rows:
        if not _fingerprint(row["id"]) or not _fingerprint(row["trace"]):
            raise ValueError("invalid deal or trace identity")
        if row["id"] in seen:
            raise ValueError("duplicate deal")
        seen.add(row["id"])
        for arm in _ARMS:
            _check_arm(row, arm, ids[arm] == ids["opponent"])
    for role in _ROLES:
        count, latency = report["decisions"][role], report["latency_ms"][role]
        # Each arm must act at least once as the opening bidder on every deal.
        # Even a three-point opening can skip the other two bids.
        minimum = (4 if role == "opponent" else 1) * n
        if (type(count) is not int or not minimum <= count <= 165 * minimum or any(
                type(latency[k]) not in (int, float) or not isfinite(latency[k]) or latency[k] <= 0
                for k in LIMITS_MS) or latency["p95"] > latency["p99"]):
            raise ValueError(f"invalid {role} decisions or latency")
    if report["digest"] != _receipt(report):
        raise ValueError("replay digest mismatch")
    stats = _statistics(rows)
    if store.encoded(stats) != store.encoded({k: report[k] for k in stats}):
        raise ValueError("inconsistent paired statistics")
    return seen


def _check(xs, floor, critical, target):
    """Invert the fixed GD mixture of nonnegative bets, using DDZ-specific floors."""
    counts = Counter(xs)

    def log_e(m):
        logs = [sum(n * log1p(f * (x - m) / (m - floor)) for x, n in counts.items())
                for f in _BETS]
        peak = max(logs)
        return peak + log(sum(exp(v - peak) for v in logs) / len(logs))

    observed, cutoff = log_e(target), log(critical)
    low, high = floor, max(xs)
    for _ in range(52):
        mid = (low + high) / 2
        if mid == low or mid == high:
            break
        if log_e(mid) > cutoff:
            low = mid
        else:
            high = mid
    return dict(n=len(xs), mean=sum(xs) / len(xs), lower=low, target=target, floor=floor,
                log_e=observed, passed=observed > cutoff)


def decide(a: dict, b: dict, attempt: int = 1, *, anchors=(), expected_anchors=()) -> dict:
    """Require pooled clipped superiority and win noninferiority plus every local veto."""
    reasons, checks, guards = [], {}, {}
    if type(attempt) is not int or attempt < 1:
        return dict(passed=False, reasons=["attempt must be a positive integer"], checks={}, guards={})
    critical = 20 * attempt * (attempt + 1)
    reports = [("A", a, None), ("B", b, None)]
    if (not isinstance(anchors, (tuple, list)) or not isinstance(expected_anchors, (tuple, list))
            or len(anchors) != len(expected_anchors)
            or not all(_fingerprint(x) for x in expected_anchors)
            or len(set(expected_anchors)) != len(expected_anchors)):
        reasons.append("expected one anchor report per distinct frozen opponent digest")
    else:
        reports.extend((f"anchor[{i}]", report, expected_anchors[i])
                       for i, report in enumerate(anchors))

    seen, pooled = set(), []
    locked = None
    for label, report, anchor in reports:
        try:
            deals = _validate(report, anchor)
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            reasons.append(f"{label}: {exc}")
            continue
        arms = tuple(report["models"][r] for r in _ARMS)
        if locked is None:
            locked = arms
        if arms != locked:
            reasons.append(f"{label}: model identities differ across batches")
            continue
        if seen & deals:
            reasons.append(f"{label}: overlapping deals across batches")
            continue
        seen.update(deals)
        if anchor is None:
            pooled.extend(report["rows"])
        for role in (("candidate",) if anchor is None else ("candidate", "opponent")):
            for metric, limit in LIMITS_MS.items():
                if report["latency_ms"][role][metric] > limit:
                    reasons.append(f"{label}: {role} {metric} exceeds {limit} ms")
        guard = dict(n=len(deals), opponent=report["models"]["opponent"])
        minima = _BATCH_MIN if anchor is None else _ANCHOR_MIN
        for key, target in minima.items():
            mean = report[key]["mean"]
            guard[key] = dict(mean=mean, target=target, passed=mean >= target)
            if mean < target:
                reasons.append(f"{label}.{key}: mean below {target}")
        guards[label] = guard

    summary = {}
    if len(pooled) == 2 * FINAL_BATCH:
        summary = _statistics(pooled)
        columns = dict(zip(_METRICS, zip(*map(_values, pooled)), strict=True))
        # With two winning farmers the incumbent can average +4 after clipping
        # and win 2/3 of seats. Its raw zero sum does not survive clipping.
        for key, floor in (("delta_net", -4 * CLIP / 3), ("delta_win", -2 / 3)):
            target = _BATCH_MIN[key]
            name = "pooled." + key
            xs = [x / _METRICS[key] for x in columns[key]]
            checks[name] = _check(xs, floor, critical, target)
            if not checks[name]["passed"]:
                reasons.append(f"{name}: adjusted lower bound must exceed {target}")
    return dict(passed=not reasons, reasons=reasons, checks=checks, guards=guards, pooled=summary,
                attempt=attempt, alpha=1 / critical, q=1 / critical, critical_e=critical,
                limits_ms=LIMITS_MS.copy())
