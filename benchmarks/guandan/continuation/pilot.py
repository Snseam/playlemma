"""Measure the incremental rejection rate on fresh, unfiltered Regain games."""
from collections import Counter
import json
from pathlib import Path
from random import Random
from time import perf_counter

from benchmarks.guandan import run
from benchmarks.guandan.dmc import match as dmc
from benchmarks.guandan.regain import match as prior
from engines.guandan import tempo
from engines.guandan.search import LeadSearch
from projects.guandan.cards import legal
from projects.guandan.game import deal
from research.guandan import continuation, regain

HERE = Path(__file__).resolve().parent
TRACE, REPORT = HERE/'pilot.jsonl', HERE/'pilot.json'
SCREEN = dict(first=85900001, deals=39, min_filtered=5, min_fraction=0.10)


def inputs():
    old = prior.definition()
    if (run.digest(prior.LOCK) != '70ad7761164452ee2228ef4b79efcef137fdc6feac9f4b9f4e6a9b96997269b7'
            or old != json.loads(prior.LOCK.read_text())['lock']['definition']):
        raise ValueError('Regain changed')
    for path in (Path(__file__), Path(continuation.__file__), prior.LOCK):
        old['sources'][str(path.resolve().relative_to(run.ROOT))] = run.digest(path)
    return dict(screen=SCREEN, sha256=old['sources'], danzero=old['danzero'])


def plan():
    for i in range(SCREEN['deals']):
        yield [(prior.PAIRS[1], SCREEN['first']+i, 2+i%13, side) for side in (0, 1)]


def independent(obs, e, checks):
    """Suit-level exact cover using the original (uncompressed) LeadSearch."""
    m = obs.moves[e['proposal']]
    _, free = tempo._reserve(obs.hand, obs.moves, obs.level)
    for c in m.cards:
        free.remove(c)
    hand = tuple(free)
    search = LeadSearch(hand, obs.level)
    before = search.minimum(hand)
    if before != e['after'] or before != e['base_after']:
        raise ValueError('incorrect pre-reply length')
    expected = []
    for reply in legal(hand, obs.level, m):
        if (reply.kind == m.kind and reply.strength(obs.level)[1] >= 14
                and reply.strength(obs.level)[1] >= m.strength(obs.level)[1]+2):
            expected.append([obs.moves.index(reply), search.after(hand, reply.cards)])
    valid = sorted(i for i,n in expected if n == before-1)
    if (not expected or sorted(expected) != sorted(e['replies']) or valid != sorted(e['valid'])
            or (e['choice'] != e['base']) != bool(valid)):
        raise ValueError('independent reply enumeration mismatch')
    checks.update(reply_sets=1, individual_replies=len(expected))


def audit():
    players = prior.prior.players()
    rng = Random(60311)
    checks = Counter()
    for line, cases in zip(TRACE.read_text().splitlines(), plan(), strict=True):
        dmc.guard()
        for row, case in zip(json.loads(line), cases, strict=True):
            prior.verify(row, case, players, checks, True)
            state = deal(row['seed'], row['level'])
            for idx in row['moves']:
                if state.turn % 2 == row['side'] and not state.order and state.target is None:
                    obs = state.observe()
                    base = players[0](obs)
                    proposed, proof = regain.choose(obs, base)
                    actual, ev = continuation.restrict(obs, base, proposed, proof)
                    alt = dmc.permute(state, rng)
                    alt_obs = alt.observe()
                    if alt_obs != obs or continuation.choose(alt_obs, players[0](alt_obs)) != (actual, ev):
                        raise ValueError('private cards affected decision')
                    checks['continuation_swaps'] += int(alt.hands != state.hands)
                    if proposed != base:
                        checks[ev['reason']] += 1
                        if ev['reason'] != 'budget':
                            independent(obs, ev, checks)
                state = state.play(idx)
    if checks['improved'] != checks['keep']+checks['split']+checks['budget']:
        raise ValueError('proposal count mismatch')
    fraction = checks['split']/max(1, checks['improved'])
    proceed = (checks['split'] >= SCREEN['min_filtered'] and fraction >= SCREEN['min_fraction']
               and checks['keep'] > 0 and checks['continuation_swaps'] > 0)
    return dict(checks=dict(checks), fraction=fraction, proceed=proceed)


def main():
    dmc.guard()
    spec = inputs()
    if REPORT.exists():
        saved = json.loads(REPORT.read_text())
        if saved['inputs'] != spec or saved['trace'] != run.digest(TRACE) or saved['result'] != audit():
            raise ValueError('pilot changed')
        print('verified', saved['result'])
        return
    v7, _ = prior.prior.players()
    agent = prior.Candidate(v7)
    run.PLAYERS['Regain'] = agent
    start, started = perf_counter(), dmc.now()
    with TRACE.open('x') as out:
        for cases in plan():
            dmc.guard()
            rows = []
            for case in cases:
                agent.events = []
                r = run.game(*case)
                r['leads'] = agent.events
                rows.append(r)
            print(json.dumps(rows, separators=(',', ':'), allow_nan=False), file=out, flush=True)
    wall = perf_counter()-start
    begin = perf_counter()
    result = audit()
    run.write_json(REPORT, dict(started=started, inputs=spec, result=result, trace=run.digest(TRACE),
                                wall_s=round(wall, 3), replay_s=round(perf_counter()-begin, 3)))
    print(result)


if __name__ == '__main__':
    main()
