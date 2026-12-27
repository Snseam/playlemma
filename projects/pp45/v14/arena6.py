"""Resumable paired league contests. Cached calls are unsuitable for timing claims."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from collections import Counter
import json
import time
from pp45.engine import deal
from pp45.player import View
from challenge.stats import verify

MODES = ('deep', 'specialist')


def init(config=None):
    global actors
    from .focused import Focus as Agent
    from v13.compact import Specialist
    from v12.deep import choose
    actors = {'candidate': Agent(**(config or {})), 'specialist': Specialist(), 'deep': choose}


def family(name, view):
    if name == 'candidate':
        a=actors[name]
        if a.stop or a.early or view.opp_n<=a.limit:
            return name
    if name == 'specialist' and view.opp_n<=3:
        return name
    return 'deep'


def play(args):
    """One row per deal, containing both swapped-seat pairs and a shared cache."""
    start, n = args
    rows = []
    for seed in range(start, start + n):
        cache = {}
        counts = Counter()
        games = {}
        elapsed = {}
        for mode in MODES:
            pair = []
            cpu = [0, 0]
            wall = [0, 0]
            calls = [0, 0]
            for seat in (0, 1):
                state = deal(seed)
                first = state.turn
                steps = []
                while state.winner is None:
                    view = View.from_state(state)
                    side = int(state.turn != seat)
                    if len(view.actions) == 1:
                        action = 0
                    else:
                        name = mode if side else 'candidate'
                        key = family(name, view), view
                        before_cpu = time.thread_time_ns()
                        before_wall = time.perf_counter_ns()
                        if key in cache:
                            action = cache[key]
                            counts['cached'] += 1
                        else:
                            action = actors[key[0]](view)
                            if type(action) is not int or not 0 <= action < len(view.actions):
                                raise ValueError('Policy returned an invalid action')
                            cache[key] = action
                            counts[key[0]] += 1
                        cpu[side] += time.thread_time_ns() - before_cpu
                        wall[side] += time.perf_counter_ns() - before_wall
                        calls[side] += 1
                    steps.append(action)
                    state = state.play(view.actions[action])
                pair.append(dict(seed=seed, seat=seat, first=first, steps=steps,
                                 winner=state.winner, score=state.scores[seat],
                                 left=list(map(len, state.hands)), bombs=list(state.bombs)))
            games[mode] = pair
            elapsed[mode] = dict(cpu=cpu, wall=wall, calls=calls)
        rows.append(dict(seed=seed, games=games, timing=elapsed, counts=dict(counts)))
    return rows


def load(path, start=None):
    rows = []
    if Path(path).exists():
        with Path(path).open() as stream:
            for line in stream:
                row = json.loads(line)
                if set(row['games']) != set(MODES):
                    raise ValueError('Missing opponent pair')
                seed = row['seed']
                if start is not None and seed != start + len(rows):
                    raise ValueError('Resume sequence changed')
                if any([g['seed'] for g in row['games'][m]] != [seed, seed] or
                       [g['seat'] for g in row['games'][m]] != [0, 1] for m in MODES):
                    raise ValueError('Incorrect swapped-seat pair')
                rows.append(row)
    return rows


def run(folder, config, tasks, workers=8, block=4):
    """tasks are (name, start, deals), with both opponents run for every task."""
    if type(workers) is not int or workers < 1 or type(block) is not int or block < 1:
        raise ValueError('Positive integer workers and block required')
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    tasks = [list(t) for t in tasks]
    if any(len(t) != 3 or not isinstance(t[0], str) or Path(t[0]).name != t[0]
           or t[0] in ('', '.', '..') or type(t[1]) is not int
           or type(t[2]) is not int or t[2] < 1 for t in tasks):
        raise ValueError('Expected task name, start seed and positive deal count')
    if len({t[0] for t in tasks}) != len(tasks):
        raise ValueError('Duplicate task name')
    meta = folder / 'arena-config.json'
    plan = dict(config=config, tasks=tasks, opponents=list(MODES),
                timing='shared deterministic calls, not a latency benchmark')
    if meta.exists():
        if json.loads(meta.read_text()) != plan:
            raise ValueError('Resume configuration changed')
    else:
        meta.write_text(json.dumps(plan, indent=2) + '\n')
    with ProcessPoolExecutor(workers, initializer=init, initargs=(config,)) as pool:
        for name, start, n in tasks:
            path = folder / (name + '.jsonl')
            previous = load(path, start)
            if len(previous) > n:
                raise ValueError('Too many saved deals')
            for mode in MODES:
                if previous:
                    verify([r['games'][mode] for r in previous])
            jobs = [(start + i, min(block, n - i)) for i in range(len(previous), n, block)]
            with path.open('a') as stream:
                for rows in pool.map(play, jobs):
                    for row in rows:
                        stream.write(json.dumps(row, separators=(',', ':')) + '\n')
                    stream.flush()
            complete = load(path, start)
            if len(complete) != n:
                raise ValueError('Missing deals')
            print(name, n, 'deals', 4*n, 'games', flush=True)
    return [folder / (t[0] + '.jsonl') for t in tasks]
