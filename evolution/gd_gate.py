"""GD108-v1 paired evaluation and a stateless, two-batch promotion test.

The coordinator owns model freezing, fresh private deals, independent replay
and a monotone attempt ledger. No deal seeds, hands or action lists are returned.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
from functools import partial
from hashlib import sha256
import json
from math import exp, isfinite, log, log1p
from multiprocessing import get_context
from random import Random
from time import perf_counter_ns

from projects.guandan.game import RULES, deal
from . import gd_policy

BATCH = 104
FINAL_BATCH = 5 * BATCH
ANCHOR_BATCH = BATCH
LIMITS_MS = {"mean": 25.0, "p95": 100.0, "p99": 500.0}
WIN_MARGIN = .02
_BATCH_MIN = {"delta_net": 0.0, "delta_win": -WIN_MARGIN}
_ANCHOR_MIN = {"delta_net": -.10, "delta_win": -.05}
_ARMS = ("candidate", "incumbent")
_ROLES = (*_ARMS, "opponent")
_METRICS = ("win", "net", "incumbent_win", "incumbent_net", "delta_win", "delta_net")
_BETS = (.1, .25, .5, .75, .9, .99)
_DRAWS = 4000


def _digest(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                         allow_nan=False)
    return sha256(payload.encode()).hexdigest()


def _play(initial, teams, choose):
    state = initial
    samples = ([], [])
    actions = []
    while state.turn is not None:
        obs = state.observe()
        team = obs.seat % 2
        model = teams[team]
        start = perf_counter_ns()
        index = choose(obs, model)
        samples[team].append(perf_counter_ns() - start)
        state = state.play(index)  # referee checks type, range and legality
        actions.append(index)
    trace = _digest([initial.hands, initial.turn, initial.level, actions, state.order])
    return state.scores[0], trace, samples


def _paired(models, ids, item):
    identity, initial = item
    times = {r: [] for r in _ROLES}
    # Reuse only identical ordered team assignments on this immutable deal.
    # In a self-match both orientations are views of the same physical game.
    cache = {}
    pairs = {}
    traces = []
    for arm in _ARMS:
        scores = []
        for side in (0, 1):
            roles = (arm, "opponent") if side == 0 else ("opponent", arm)
            key = tuple(ids[r] for r in roles)
            if key not in cache:
                cache[key] = _play(initial, tuple(models[r] for r in roles), gd_policy.choose)
            score, trace, samples = cache[key]
            scores.append(score if side == 0 else -score)
            traces.append(trace)
            times[arm].extend(samples[side])
            times["opponent"].extend(samples[1 - side])
        pairs[arm] = scores
    # A child process has its own model copies. Check them before discarding them.
    if ids != {r: _digest(model) for r, model in models.items()}:
        raise ValueError("policy modified a frozen model")
    row = dict(id=identity, level=initial.level, **pairs, trace=_digest(traces))
    return row, len(cache), times


def _values(row):
    # A teammate's score is identical. Count it once, then average both sides.
    a, b = (row[r] for r in _ARMS)
    win, net = sum(s > 0 for s in a) / 2, sum(a) / 2
    ref_win, ref_net = sum(s > 0 for s in b) / 2, sum(b) / 2
    return win, net, ref_win, ref_net, win - ref_win, net - ref_net


def _summary(values):
    # Same resampled deal indices for both teams, both arms and every metric.
    if all(row == values[0] for row in values):
        return {name: dict(mean=x, ci95=[x, x]) for name, x in zip(_METRICS, values[0])}
    n = len(values)
    rng = Random(12341)
    samples = [[] for _ in _METRICS]
    for _ in range(_DRAWS):
        for dest, column in zip(samples, zip(*rng.choices(values, k=n))):
            dest.append(sum(column) / n)
    result = {}
    k = _DRAWS // 40
    for name, column, draws in zip(_METRICS, zip(*values), samples):
        draws.sort()
        result[name] = dict(mean=sum(column) / n, ci95=[draws[k], draws[-k-1]])
    return result


def _latency(samples):
    xs = sorted(samples)
    n = len(xs)
    return dict(mean=sum(xs) / n / 1e6, p95=xs[(95 * n - 1) // 100] / 1e6,
                p99=xs[(99 * n - 1) // 100] / 1e6)


def evaluate(candidate: dict, incumbent: dict, opponent: dict, deals: list[tuple[int, int]],
             *, workers: int = 1) -> dict:
    """Play both teams of each deal. Development ranking: delta_net.mean, delta_win.mean."""
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    models = dict(candidate=candidate, incumbent=incumbent, opponent=opponent)
    for model in models.values():
        gd_policy.validate(model)
    models = deepcopy(models)
    ids = {r: _digest(model) for r, model in models.items()}
    if not isinstance(deals, list) or not deals:
        raise ValueError("expected a nonempty list of deals")
    seen = set()
    schedule = []
    for item in deals:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            raise ValueError("expected a (seed, level) pair")
        seed, level = item
        if type(seed) is not int or type(level) is not int or not 2 <= level <= 14:
            raise ValueError("expected integer seed and level 2..14")
        initial = deal(seed, level)
        # Level, opener and seat order must not let a repeated draw pass as fresh.
        identity = _digest(sorted(initial.hands))
        if identity in seen:
            raise ValueError("duplicate initial deal")
        seen.add(identity)
        schedule.append((identity, initial))

    times = {r: [] for r in _ROLES}
    rows = []
    played = 0
    # One pool per request, no inherited coordinator state or global model slots.
    # Both map implementations yield in schedule order, including all step timings.
    play = partial(_paired, models, ids)
    with (ProcessPoolExecutor(max_workers=min(workers, len(schedule)), mp_context=get_context("spawn"))
          if workers > 1 else nullcontext()) as pool:
        results = map(play, schedule) if pool is None else pool.map(play, schedule)
        for row, games, samples in results:
            rows.append(row)
            played += games
            for role in _ROLES:
                times[role].extend(samples[role])
    result = dict(rules=RULES, models=ids, deals=len(rows), games_per_arm=2 * len(rows),
                  played_games=played, decisions={r: len(v) for r, v in times.items()},
                  rows=rows, **_summary([_values(row) for row in rows]))
    result["digest"] = _digest(result)
    result["latency_ms"] = {r: _latency(v) for r, v in times.items()}
    return result


def _receipt(report):
    return _digest({k: v for k, v in report.items() if k not in ("digest", "latency_ms")})


def same_result(a: dict, b: dict) -> bool:
    """Compare the complete deterministic payload, including logical decision counts."""
    try:
        return a["digest"] == b["digest"] == _receipt(a) == _receipt(b)
    except (KeyError, TypeError, ValueError):
        return False


def _check(xs, floor, critical, target=0.0):
    """Invert a fixed mixture of nonnegative bets on a bounded deal mean."""
    counts = Counter(xs)

    def log_e(target):
        logs = [sum(n * log1p(bet * (x - target) / (target - floor))
                    for x, n in counts.items()) for bet in _BETS]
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
    return dict(n=len(xs), mean=sum(xs) / len(xs), lower=low, target=target,
                log_e=observed, passed=observed > cutoff)


def _fingerprint(value):
    return (isinstance(value, str) and len(value) == 64
            and all(c in "0123456789abcdef" for c in value))


def _validate(report, anchor=None):
    """Rebuild the paired statistics from the score matrix before testing."""
    if report["rules"] != "GD108-v1" or report["rules"] != RULES:
        raise ValueError("wrong rules")
    ids = report["models"]
    if not isinstance(ids, dict) or set(ids) != set(_ROLES) or not all(
            _fingerprint(ids[r]) for r in _ROLES):
        raise ValueError("invalid model identities")
    if anchor is None and ids["opponent"] != ids["incumbent"]:
        raise ValueError("opponent must be the frozen incumbent")
    if anchor is not None and (ids["opponent"] != anchor or anchor == ids["incumbent"]):
        raise ValueError("expected a frozen anchor opponent distinct from the incumbent")
    if ids["candidate"] == ids["incumbent"]:
        raise ValueError("candidate equals incumbent")
    rows = report["rows"]
    n = FINAL_BATCH if anchor is None else ANCHOR_BATCH
    if (not isinstance(rows, list) or len(rows) != n or type(report["deals"]) is not int
            or report["deals"] != n):
        raise ValueError(f"expected exactly {n} complete deals")
    self_arm = next((role for role in _ARMS if ids[role] == ids["opponent"]), None)
    if (type(report["games_per_arm"]) is not int or report["games_per_arm"] != 2 * n
            or type(report["played_games"]) is not int
            or report["played_games"] != (3 if self_arm else 4) * n):
        raise ValueError("incomplete team swaps")
    seen = set()
    for row in rows:
        if not _fingerprint(row["id"]) or not _fingerprint(row["trace"]):
            raise ValueError("invalid deal or trace identity")
        if row["id"] in seen:
            raise ValueError("duplicate deal")
        seen.add(row["id"])
        if type(row["level"]) is not int or not 2 <= row["level"] <= 14:
            raise ValueError("invalid level")
        for arm in _ARMS:
            pair = row[arm]
            if (not isinstance(pair, list) or len(pair) != 2
                    or any(type(x) is not int or not 1 <= abs(x) <= 3 for x in pair)):
                raise ValueError("invalid paired signed scores")
        if self_arm and sum(row[self_arm]) != 0:
            raise ValueError(f"inconsistent {self_arm} self-play")
    if Counter(r["level"] for r in rows) != {level: n // 13 for level in range(2, 15)}:
        raise ValueError("expected equally many deals at every level 2..A")
    for role in _ROLES:
        count = report["decisions"][role]
        timing = report["latency_ms"][role]
        if type(count) is not int or count < 2 * n or any(
                type(timing[k]) not in (int, float) or not isfinite(timing[k]) or timing[k] <= 0
                for k in LIMITS_MS) or timing["p95"] > timing["p99"]:
            raise ValueError(f"invalid {role} latency")
    if report["digest"] != _receipt(report):
        raise ValueError("replay digest mismatch")
    values = [_values(row) for row in rows]
    if _summary(values) != {k: report[k] for k in _METRICS}:
        raise ValueError("inconsistent paired statistics")
    return seen, values


def decide(a: dict, b: dict, attempt: int = 1, *, anchors=(), expected_anchors=()) -> dict:
    """Test pooled net superiority AND win noninferiority. Guards can only veto."""
    reasons = []
    checks = {}
    guards = {}
    if type(attempt) is not int or attempt < 1:
        return dict(passed=False, reasons=["attempt must be a positive integer"], checks={})
    # Under the union null, promotion requires rejection of at least one *true*
    # component null. Each component may use the entire attempt's alpha.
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

    seen = set()
    locked = None
    pooled = []
    for label, report, anchor in reports:
        try:
            deals, values = _validate(report, anchor)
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
            pooled.extend(values)
        for role in (("candidate",) if anchor is None else ("candidate", "opponent")):
            for metric, limit in LIMITS_MS.items():
                if report["latency_ms"][role][metric] > limit:
                    reasons.append(f"{label}: {role} {metric} exceeds {limit} ms")

        # Point-estimate safeguards are separate from the two inferential claims.
        minima = _BATCH_MIN if anchor is None else _ANCHOR_MIN
        guard = dict(n=len(values), opponent=report["models"]["opponent"])
        for key, target in minima.items():
            mean = report[key]["mean"]
            guard[key] = dict(mean=mean, target=target, passed=mean >= target)
            if mean < target:
                reasons.append(f"{label}.{key}: mean below {target}")
        guards[label] = guard

    if len(pooled) == 2 * FINAL_BATCH:
        # The incumbent's self-match splits every deal, giving these exact floors.
        for key, column, floor in (("delta_net", -1, -3.0), ("delta_win", -2, -.5)):
            name = f"pooled.{key}"
            target = _BATCH_MIN[key]
            checks[name] = _check([v[column] for v in pooled], floor, critical, target)
            if not checks[name]["passed"]:
                reasons.append(f"{name}: adjusted lower bound must exceed {target}")
    return dict(passed=not reasons, reasons=reasons, checks=checks, guards=guards, attempt=attempt,
                alpha=1 / critical, q=1 / critical, critical_e=critical, limits_ms=LIMITS_MS.copy())
