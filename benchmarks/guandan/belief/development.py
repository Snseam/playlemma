"""Recheck every V6 pre-exit intervention on the 195-deal development set.

Select once at a DanLM self-play node, play one change, finish with plain DanLM.
Multiple nodes of one deal are correlated. This is NOT the paired evaluation.
"""
import json
from pathlib import Path
from collections import Counter

from projects.guandan.game import deal
from benchmarks.guandan.frontier.external import DanLM
from research.guandan.belief import decision

HERE = Path(__file__).parent
FIRST, N = 85100001, 195


def generate():
    model = DanLM()
    for i in range(N):
        s = deal(FIRST+i, 2+i%13)
        records = []
        while s.turn is not None:
            obs = s.observe()
            if len(obs.moves) == 1:
                s = s.play(0)
                continue
            q = model.forward(*model.inputs(obs))
            a = int(q.argmax())
            if not obs.order:
                choice, search = decision(model, obs, q)
                if search:
                    record = dict(seed=FIRST+i, step=len(s.history), seat=s.turn, original=a,
                                  choice=choice)
                    if choice != a:
                        other = s.play(choice)
                        while other.turn is not None:
                            other = other.play(model(other.observe()))
                        record['new'] = other.scores[s.turn]
                    records.append(record)
            s = s.play(a)
        for record in records:
            if 'new' in record:
                record['old'] = s.scores[record['seat']]
            yield record


def summarize(records):
    changes = [r for r in records if r['choice'] != r['original']]
    flips = Counter(int(r['new']>0)-int(r['old']>0) for r in changes)
    return dict(candidates=len(records), changes=len(changes), flips=flips[1], losses=flips[-1],
                gain=sum(r['new']-r['old'] for r in changes),
                flip_deals=len({r['seed'] for r in changes if r['old']*r['new'] < 0}))


if __name__ == '__main__':
    records = [json.loads(s) for s in (HERE/'development.jsonl').read_text().splitlines()]
    for actual, expected in zip(generate(), records, strict=True):
        if actual != expected:
            raise ValueError((actual, expected))
    print(summarize(records))
