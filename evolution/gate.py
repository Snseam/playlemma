"""PP45 standard (10-point bombs). Inputs must already have passed replay.

The caller owns deal isolation, protocol freezing, the attempt ledger and timing
collection. This module has no state and never makes a release decision itself.
"""

from math import exp, isfinite, log

import numpy as np


_METRICS = ("win", "net", "remaining", "shutout", "bombs")
_FRACTIONS = (.02, .05, .10, .20, .40, .60, .80, .95)
_BOOTSTRAP_SEED = 270116
_BASELINES = ("deep", "specialist")


def _positive_int(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _names(obj):
    if (not isinstance(obj, dict) or not obj
            or any(not isinstance(k, str) or not k.strip() for k in obj)):
        raise ValueError("Expected a nonempty version map")
    return sorted(obj)


def _game(g, seat):
    if (not isinstance(g, dict) or type(g.get("seat")) is not int or g["seat"] != seat
            or type(g.get("winner")) is not int or g["winner"] not in (0, 1)
            or type(g.get("score")) is not int
            or not isinstance(g.get("steps"), list) or not g["steps"]
            or any(type(i) is not int or i < 0 for i in g["steps"])):
        raise ValueError("Invalid seat, winner, score or action indices")
    for key, maximum in (("left", 15), ("bombs", 3)):
        pair = g.get(key)
        if (not isinstance(pair, list) or len(pair) != 2
                or any(type(x) is not int or not 0 <= x <= maximum for x in pair)):
            raise ValueError(f"Invalid {key}")
    winner, left, bombs = g["winner"], g["left"], g["bombs"]
    if left[winner] != 0 or not left[1 - winner]:
        raise ValueError("Inconsistent remaining cards")
    remaining = left[1 - seat] - left[seat]
    shutout = remaining if abs(remaining) == 15 else 0
    bonus = 10 * (bombs[seat] - bombs[1 - seat])
    if remaining + shutout + bonus != g["score"]:
        raise ValueError("PP45 settlement mismatch")
    return (winner == seat, g["score"], remaining, shutout, bonus)


def _paired(rows, control):
    """Build one observation per deal, version and opponent, retaining zeros."""
    if not isinstance(rows, list) or not rows or not all(isinstance(r, dict) for r in rows):
        raise ValueError("Expected nonempty deal records")
    arms = _names(rows[0].get("games"))
    if control not in arms:
        raise ValueError("Missing control")
    opponents = _names(rows[0]["games"][control])
    table = {a: {o: np.empty((len(rows), len(_METRICS))) for o in opponents} for a in arms}
    changes = {a: {o: np.empty(len(rows), dtype=int) for o in opponents} for a in arms}
    batches = []
    seen = set()
    for i, row in enumerate(rows):
        seed, batch, games = row.get("seed"), row.get("batch"), row.get("games")
        if type(seed) is not int or seed in seen or batch not in ("dev", "A", "B"):
            raise ValueError("Invalid batch or repeated/invalid seed")
        seen.add(seed)
        batches.append(batch)
        if _names(games) != arms or any(_names(games[a]) != opponents for a in arms):
            raise ValueError("Incomplete or inconsistent match matrix")
        for op in opponents:
            for arm in arms:
                pair = games[arm][op]
                if not isinstance(pair, list) or len(pair) != 2:
                    raise ValueError("Expected a seat-swapped pair")
                first, second = _game(pair[0], 0), _game(pair[1], 1)
                table[arm][op][i] = [(x + y) / 2 for x, y in zip(first, second)]
            reference = games[control][op]
            for arm in arms:
                changes[arm][op][i] = sum(g["steps"] != ref["steps"]
                                           for g, ref in zip(games[arm][op], reference))
    return table, changes, np.asarray(batches)


def _intervals(values, draws):
    # Each draw uses the same multiplicities across seats, arms and opponents.
    n, width = values.shape
    rng = np.random.default_rng(_BOOTSTRAP_SEED)
    samples = np.empty((draws, width))
    probabilities = np.full(n, 1 / n)
    block = max(1, 1_000_000 // n)
    for start in range(0, draws, block):
        batch = samples[start:start + block]
        counts = rng.multinomial(n, probabilities, len(batch))
        batch[:] = counts @ values / n
    return np.column_stack((values.mean(axis=0), np.quantile(samples, [.025, .975], axis=0).T))


def summarize(rows: list[dict], *, control: str, draws: int = 4000) -> dict:
    """Descriptive, equal-opponent whole-deal bootstrap with a local fixed seed.

    Changed games count divergent move sequences against the paired control.
    This identifies actual reselection under a shared deterministic opponent.
    Win rates and their deltas are fractions. All score components are per game.
    """
    _positive_int(draws, "draws")
    table, changes, _ = _paired(rows, control)
    n = len(rows)
    opponents = list(table[control])
    arms = {arm: {} for arm in table}
    weighted = {}
    series = []
    for arm, matchups in table.items():
        paired = []
        for op, values in matchups.items():
            data = np.column_stack((values, values - table[control][op]))
            paired.append(data)
            changed = changes[arm][op]
            win = values[:, 0]
            arms[arm][op] = dict(
                double_wins=int((win == 1).sum()), double_losses=int((win == 0).sum()),
                splits=int((win == .5).sum()), changed_games=int(changed.sum()),
                changed_rate=float(changed.mean() / 2), changed_deals=int(np.count_nonzero(changed)),
                changed_win_deals=int(np.count_nonzero(data[:, len(_METRICS)])),
                changed_net_deals=int(np.count_nonzero(data[:, len(_METRICS) + 1])),
            )
            series.append((arms[arm][op], data))
        weighted[arm] = {}
        series.append((weighted[arm], np.mean(paired, axis=0)))
    names = (*_METRICS, *("delta_" + name for name in _METRICS))
    intervals = _intervals(np.column_stack([data for _, data in series]), draws)
    for (report, _), block in zip(series, np.split(intervals, len(series))):
        for name, (mean, lo, hi) in zip(names, block):
            report[name] = dict(mean=float(mean), ci95=[float(lo), float(hi)])
    return dict(deals=n, control=control, opponents=opponents, arms=arms, weighted=weighted,
                bootstrap=dict(draws=draws, seed=_BOOTSTRAP_SEED, unit="deal"))


def _check(xs, floor, target, critical):
    """Invert the fixed betting mixture. Only the log test determines passage."""
    values, counts = np.unique(xs, return_counts=True)
    if not floor < target or not np.isfinite(values).all() or values[0] < floor:
        raise ValueError("Invalid threshold or unbounded observations")
    fractions = np.asarray(_FRACTIONS)[:, None]

    def log_e(m):
        logs = np.log1p(fractions * ((values - m) / (m - floor))) @ counts
        peak = float(logs.max())
        return peak + log(float(np.exp(logs - peak).mean()))

    observed = log_e(target)
    cutoff = log(critical)
    # E(m) decreases in m. If every value is the floor, no m is rejected.
    low, high = float(floor), float(values[-1])
    for _ in range(56):
        mid = (low + high) / 2
        if mid == low or mid == high:
            break
        if log_e(mid) > cutoff:
            low = mid
        else:
            high = mid
    return dict(n=len(xs), mean=float(np.mean(xs)), floor=floor, target=target, lower=low,
                log_e=observed, e=exp(observed) if observed < 709 else None,
                passed=observed > cutoff)


def _number(record, key):
    x = record.get(key) if isinstance(record, dict) else None
    if type(x) not in (float, int) or not isfinite(x) or x < 0:
        raise ValueError(f"Expected finite nonnegative {key}")
    return x


def _timing_checks(candidate, timing, limits):
    checks = {}
    if not isinstance(timing, dict) or not {candidate, *_BASELINES} <= timing.keys():
        raise ValueError("Missing candidate or benchmark timing")
    for arm, t in timing.items():
        for key in ("cpu_ms", "wall_ms", "p95_ms", "p99_ms"):
            _number(t, key)
        if t["p95_ms"] > t["p99_ms"]:
            raise ValueError("Inconsistent timing percentiles")
        _positive_int(t.get("count"), "timing count")
        for key in ("errors", "timeouts"):
            if type(_number(t, key)) is not int:
                raise ValueError(f"Invalid {key} count")
            checks[f"{arm}.{key}"] = t[key] == 0
    measured = timing[candidate]
    for baseline in _BASELINES:
        ref = timing[baseline]
        checks[f"{baseline}.count"] = measured["count"] == ref["count"]
        for key in ("cpu_ms", "wall_ms"):
            checks[f"{baseline}.{key}"] = measured[key] <= ref[key]
    for key in ("p95_ms", "p99_ms"):
        checks[key] = measured[key] <= _number(limits, key)
    return checks


def judge(rows: list[dict], *, candidate: str, control: str, opponents: list[str],
          attempt: int, deals_per_batch: int, timing: dict, limits: dict) -> dict:
    """Fixed A/B test. Margins are nonnegative tolerances, win in fractions.

    Every listed opponent is protected against regression. The current control
    and both original baselines (deduplicated) are also challenged directly.
    """
    _positive_int(attempt, "attempt")
    _positive_int(deals_per_batch, "deals_per_batch")
    if not isinstance(candidate, str) or not isinstance(control, str) or candidate == control:
        raise ValueError("Expected a distinct candidate and control")
    direct = list(dict.fromkeys((*_BASELINES, control)))
    if (not isinstance(opponents, list) or not all(isinstance(o, str) for o in opponents)
            or len(set(opponents)) != len(opponents) or not set(direct) <= set(opponents)):
        raise ValueError("Invalid or incomplete opponent pool")
    gain = _number(limits, "min_gain")
    win_margin = _number(limits, "win_margin")
    net_margin = _number(limits, "net_margin")
    if win_margin >= 1 or net_margin >= 120:
        raise ValueError("Noninferiority threshold must exceed the outcome floor")
    budgets = _timing_checks(candidate, timing, limits)
    table, _, batches = _paired(rows, control)
    if set(table) != {candidate, control} or set(table[control]) != set(opponents):
        raise ValueError("Match matrix differs from the frozen protocol")
    tests = {}
    for batch in ("A", "B"):
        mask = batches == batch
        if len(rows) != 2 * deals_per_batch or mask.sum() != deals_per_batch:
            raise ValueError("Expected two complete confirmation batches")
        for op in direct:
            values = table[candidate][op][mask]
            tests[f"direct.{batch}.{op}.win"] = (values[:, 0], 0, .5)
            tests[f"direct.{batch}.{op}.net"] = (values[:, 1], -60, 0)
    gains = []
    for op in opponents:
        delta = table[candidate][op] - table[control][op]
        gains.append(delta[:, 1])
        tests[f"paired.{op}.delta_win"] = (delta[:, 0], -1, -win_margin)
        tests[f"paired.{op}.delta_net"] = (delta[:, 1], -120, -net_margin)
    tests["weighted.delta_net"] = (np.mean(gains, axis=0), -120, gain)

    # 1 / q = M * t * (t+1) / .05. Keep the critical value exact.
    denominator = 20 * attempt * (attempt + 1)
    critical = denominator * len(tests)
    checks = {name: _check(*spec, critical) for name, spec in tests.items()}
    reasons = [name for name, check in checks.items() if not check["passed"]]
    reasons.extend(f"timing.{name}" for name, ok in budgets.items() if not ok)
    return dict(passed=not reasons, reasons=reasons, checks=checks, timing_checks=budgets,
                attempt=attempt, alpha=1 / denominator, tests=len(tests), q=1 / critical,
                critical_e=critical, fractions=list(_FRACTIONS))
