"""V5 self-play, equal residual hands for a paired take/pass intervention."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from random import Random
import sys
from time import perf_counter

from benchmarks.guandan import run
from engines.guandan import tempo
from projects.guandan.game import deal
from research.guandan.initiative import FEATURES, candidate, features

HERE = Path(__file__).resolve().parent
SPLITS = dict(smoke=(85400001, 13), train=(85410001, 3900), validation=(85420001, 260),
              pilot=(85430001, 130), development=(85440001, 1560))


def check():
    marker = os.getenv('GD_STOP')
    if marker and Path(marker).exists():
        raise SystemExit('STOP')


def deals(split):
    first, count = SPLITS[split]
    for offset in range(count):
        yield first + offset, 2 + offset % 13


def finish(state):
    while state.turn is not None:
        state = state.play(tempo.choose(state.observe()))
    return state


def interventions(seed, level):
    state = deal(seed, level)
    windows = []
    while state.turn is not None:
        obs = state.observe()
        comp = tempo.compare(obs)
        action = comp.best[0]
        active = candidate(obs, comp)
        if active is not None:
            windows.append((state, active))
        state = state.play(action)

    # The referee uses the true residual allocation only to generate labels.
    # One of the two branches is exactly the original self-play continuation.
    rng = Random(seed+9245)
    frames = []
    for base, active in rng.sample(windows, min(6, len(windows))):
        obs = base.observe()
        comp = tempo.compare(obs)
        a = comp.best[0]
        x = features(obs, comp, active)
        other = finish(base.play(0 if a else active))
        take, give = (state, other) if a else (other, state)
        t = take.scores[obs.seat]
        g = give.scores[obs.seat]
        if len(x) != len(FEATURES):
            raise ValueError('feature width')
        frames.append(dict(step=len(obs.history), seat=obs.seat, active=active,
                           original=a, take=t, give=g, x=x))
    return dict(seed=seed, level=level, windows=len(windows), frames=frames)


def collect(split):
    trace = HERE/f'{split}.jsonl'
    meta = HERE/f'{split}.json'
    started = datetime.now(timezone.utc).isoformat()
    start = perf_counter()
    frames = windows = 0
    with trace.open('x') as out:
        for i, (seed, level) in enumerate(deals(split), 1):
            check()
            record = interventions(seed, level)
            print(json.dumps(record, separators=(',', ':')), file=out, flush=True)
            frames += len(record['frames'])
            windows += record['windows']
            if i%130 == 0:
                print(split, i, frames, round(perf_counter()-start, 2), flush=True)
    run.write_json(meta, dict(deals=i, started=started, windows=windows, labels=frames,
                            sha256=run.digest(trace), wall_s=round(perf_counter()-start, 3)))
    print(meta.read_text())


if __name__ == '__main__':
    for split in sys.argv[1:]:
        if split not in ('smoke', 'train', 'validation'):
            raise ValueError(split)
        collect(split)
