"""Seat-swapped games, legal replay, isolated timing and resumable deal blocks."""
from functools import lru_cache
from pathlib import Path
from random import Random
from time import monotonic, perf_counter_ns, process_time_ns

import numpy as np
from pp45.engine import deal
from pp45.player import View

from . import policies
from .store import digest, read, seal


def outcome(s, seat, steps):
    if s.winner is None:
        raise ValueError("incomplete game")
    return dict(seat=seat, steps=steps, score=s.scores[seat], winner=s.winner,
                bombs=list(s.bombs), left=list(map(len, s.hands)))


def replay(seed, steps):
    s = deal(seed)
    for i in steps:
        if type(i) is not int or not 0 <= i < len(s.actions()):
            raise ValueError("illegal replay")
        s = s.play(s.actions()[i])
    if s.winner is None:
        raise ValueError("truncated replay")
    return s


def check_game(seed, game, seat):
    end = replay(seed, game["steps"])
    if outcome(end, seat, game["steps"]) != game:
        raise ValueError("replay result differs")
    return len(game["steps"])


def verify(rows, seeds, arms, opponents, batch):
    if len(rows) != len(seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("incomplete or duplicate block")
    steps = 0
    for seed, row in zip(seeds, rows):
        if (row["seed"] != seed or row["batch"] != batch or
                set(row["games"]) != set(arms)):
            raise ValueError("wrong deal or version")
        for data in row["games"].values():
            if set(data) != set(opponents):
                raise ValueError("missing opponent")
            for pair in data.values():
                if len(pair) != 2:
                    raise ValueError("missing paired seat")
                for seat, g in enumerate(pair):
                    steps += check_game(seed, g, seat)
    return dict(deals=len(rows), games=len(rows) * 2 * len(arms) * len(opponents), steps=steps)


@lru_cache(maxsize=24)
def _player(home, name):
    return policies.player(home, name)


def _development(home, version, view, cache):
    key = (version, view)
    if key not in cache:
        if version == "specialist" and view.opp_n > 3:
            action = _development(home, "deep", view, cache)
        elif version not in policies.BUILTINS and view.opp_n not in (2, 3):
            action = _development(home, "deep", view, cache)
            rerank = _player(home, version).rerank
            if rerank:
                action = rerank(view, action)
        else:
            action = _player(home, version)(view)
        cache[key] = action
    return cache[key]


def game(home, seed, versions, seat, cache=None, step_ms=5000, game_ms=30000):
    """Memoize identical *public* positions in development only, never across deals."""
    if cache is None:
        policies.clear()
    s, steps = deal(seed), []
    elapsed = [0, 0]
    while s.winner is None:
        view = View.from_state(s)
        version = versions[view.seat]
        if len(view.actions) == 1:
            i = 0
        else:
            t = perf_counter_ns()
            i = (_player(home, version)(view) if cache is None
                 else _development(home, version, view, cache))
            cost = perf_counter_ns() - t
            elapsed[view.seat] += cost
            if cost > step_ms * 1e6 or elapsed[view.seat] > game_ms * 1e6:
                raise TimeoutError(f"policy deadline: {version}")
            if type(i) is not int or not 0 <= i < len(view.actions):
                raise ValueError(f"illegal move by {version}")
        steps.append(i)
        s = s.play(view.actions[i])
    return outcome(s, seat, steps)


def _pair(task):
    home, seed, batch, arms, opponents, limits = task
    data = {v: {} for v in arms}
    cache = {} if batch == "dev" else None
    jobs = [(arm, op) for arm in arms for op in opponents]
    Random(seed ^ 0xB027).shuffle(jobs)
    for arm, op in jobs:
        data[arm][op] = [
            game(home, seed, versions, seat, cache, limits["step_ms"], limits["game_ms"])
            for seat, versions in enumerate(((arm, op), (op, arm)))]
    return dict(seed=seed, batch=batch, games=data)


def check_stop(home, deadline):
    if (home / "STOP").exists() or monotonic() >= deadline:
        raise InterruptedError("STOP or time budget reached. Resume with the same home.")


def blocks(pool, home, folder, jobs, worker, deadline, size=16):
    """Seal complete logical shards only. Incomplete shards cannot enter selection."""
    result = []
    for start in range(0, len(jobs), size):
        check_stop(home, deadline)
        part = jobs[start:start+size]
        path = folder / f"{start:07d}.json"
        key = digest([job[1:] for job in part])
        if path.exists():
            record = read(path)
            if record["input"] != key or digest(record["data"]) != record["digest"]:
                raise ValueError(f"changed shard {path}")
        else:
            data = list(pool.map(worker, part))
            record = dict(input=key, data=data, digest=digest(data))
            seal(path, record)
        result.extend(record["data"])
    return result


def matches(pool, home, folder, seeds, batch, arms, opponents, limits, deadline):
    jobs = [(home, seed, batch, arms, opponents, limits) for seed in seeds]
    records = blocks(pool, home, folder, jobs, _pair, deadline)
    counts = verify(records, seeds, arms, opponents, batch)
    return records, dict(**counts, digest=digest(records))


def views(seeds):
    """Independent public decisions along cheap frozen trajectories, no screening by results."""
    pure = policies.player(Path("."), "pure")
    for seed in seeds:
        s = deal(seed)
        while s.winner is None:
            v = View.from_state(s)
            if len(v.actions) > 1:
                yield v
            s = s.play(v.actions[pure(v)])


def measure(home, seeds, versions, limits, deadline):
    actors = {v: policies.player(home, v) for v in versions}
    samples = {v: [] for v in actors}
    order = list(actors)
    rng = Random(4611057)
    for j, view in enumerate(views(seeds)):
        check_stop(home, deadline)
        rng.shuffle(order)
        for version in order:
            policies.clear()
            t, c = perf_counter_ns(), process_time_ns()
            i = actors[version](view)
            cpu, wall = (process_time_ns()-c)/1e6, (perf_counter_ns()-t)/1e6
            if type(i) is not int or not 0 <= i < len(view.actions):
                raise ValueError("illegal timed action")
            if j:
                samples[version].append([cpu, wall])
    results = {}
    for version, data in samples.items():
        if not data:
            raise ValueError("insufficient timing positions")
        cpu, wall = np.asarray(data).T
        results[version] = dict(cpu_ms=float(cpu.mean()), wall_ms=float(wall.mean()),
                                p95_ms=float(np.percentile(wall, 95)), p99_ms=float(np.percentile(wall, 99)),
                                count=len(data), errors=0, timeouts=int(sum(wall > limits["step_ms"])))
    return results, samples
