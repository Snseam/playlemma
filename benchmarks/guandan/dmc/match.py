"""One frozen comparison of the autonomous V7 against public DanZero DMC."""
from collections import Counter
from dataclasses import fields, replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
from random import Random
import sys
from time import perf_counter, sleep
from types import SimpleNamespace

from benchmarks.guandan import run
from benchmarks.guandan.frontier import external
from benchmarks.guandan.initiative import match as v7
from projects.guandan.cards import show
from projects.guandan.game import Observation, deal
from research.guandan.danzero_check import reference

HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / 'protocol.json'
PAIR = 'V7-DanZero'
SCHEDULE = {'pilot': [85600001, 13], 'test': [85610001, 156]}
OBS_FIELDS = 'seat hand counts level target leader order history tribute resisted moves'.split()
PLAN = dict(pair=PAIR, rules='GD108-v1', schedules=SCHEDULE, level='2 + offset % 13',
            sides=[0, 1], inputs=OBS_FIELDS, bootstrap=run.PLAN['bootstrap'],
            primary='test only: both 95% lower bounds strictly above 50% head and 0 signed levels',
            pilot='check public observations, pinned DMC features and all actions; never pool',
            test='one fixed sample without early stopping; referee and both policies replay every game')


def now():
    return datetime.now(timezone.utc).isoformat()


def guard():
    while True:
        v7.check()
        marker = os.getenv('GD_STOP')
        if marker:
            gate = Path(marker).with_name('gate.json')
            if gate.exists() and json.loads(gate.read_text())['action'] != 'run':
                raise SystemExit('quota gate closed')
        if sys.platform != 'darwin' or os.getloadavg()[0] <= 2 * os.cpu_count():
            return
        sleep(2)


def identity():
    if [f.name for f in fields(Observation)] != OBS_FIELDS:
        raise ValueError('unexpected player input')
    if (run.digest(v7.PROTOCOL) != '99aefa8bfc0b038094b803264d2a339f6ecb8701f7ac9ee39b15e9ee0c5a5526'
            or run.digest(v7.MODEL) != '4f739f92e1cf96490a7409153f8a15f74a9b467596ab651377ee32cbcaf3c558'):
        raise ValueError('not the frozen autonomous V7')
    v7.verify()
    files = [Path(__file__), Path(external.__file__), run.ROOT/'research/guandan/danzero_check.py',
             v7.PROTOCOL, v7.MODEL]
    sources = {str(p.resolve().relative_to(run.ROOT)): run.digest(p) for p in files}
    upstream = {name: dict(source=url, sha256=run.digest(external.verified(name)))
                for name, (url, _) in external.FILES.items() if name.startswith('dz/')}
    return dict(plan=PLAN, sources=sources, danzero=upstream)


def setup():
    guard()
    players = v7.Log(v7.verify()), external.DanZero()
    run.PLAYERS.update(V7=players[0], DanZero=players[1])
    return players


def paths(split):
    return HERE/f'{split}.jsonl', HERE/f'{split}.json'


def schedule(split):
    first, n = SCHEDULE[split]
    return [(first+i, 2+i%13) for i in range(n)]


def cases(seed, level):
    return [(PAIR, seed, level, side) for side in PLAN['sides']]


def client(seat, funcs):
    return SimpleNamespace(mypos=seat, history_action={s: [] for s in range(4)},
                           action_seq=[], action_order=[], remaining={s: 27 for s in range(4)},
                           other_left_hands=[2]*54, flag=0, over=[],
                           proc_universal=lambda h, r: funcs['proc_universal'](None, h, r))


def check_features(obs, c, funcs, dz, counters):
    rank = external.RANKS[obs.level]
    hand = [external.FACES[x] for x in obs.hand]
    if not c.flag:
        for code in funcs['card2num'](hand):
            c.other_left_hands[code] -= 1
        c.flag = 1
    # The upstream client stops when a team took first and second.
    if len(obs.order) >= 2 and obs.order[0] % 2 == obs.order[1] % 2:
        counters['post_double_skipped'] += 1
        return
    msg = dict(handCards=hand, curRank=rank, selfRank=rank, oppoRank=rank,
               indexRange=len(obs.moves)-1, actionList=list(map(external._message, obs.moves)))
    expected = funcs['prepare'](c, msg)['x_batch']
    if not dz.np.array_equal(expected, dz.features(obs)):
        raise ValueError('DMC feature mismatch')
    counters['dmc_decisions'] += 1
    counters['dmc_action_rows'] += len(expected)


def permute(state, rng):
    hidden = [s for s in range(4) if s != state.turn]
    pool = [card for s in hidden for card in state.hands[s]]
    rng.shuffle(pool)
    hands = list(state.hands)
    for s in hidden:
        n = len(hands[s])
        hands[s] = tuple(sorted(pool[:n]))
        del pool[:n]
    return replace(state, hands=tuple(hands))


def decision(move):
    return dict(label=move.label(), cards=show(move.cards))


def replay(row, case, players, funcs, counters, examples):
    """Referee-only replay first, then recalculate every decision from Observation."""
    actor, dz = players
    v7.audit(row, case, actor, full=False)
    _, seed, level, side = case
    state = deal(seed, level)
    clients = [client(s, funcs) for s in range(4)] if funcs else []
    rng = Random(4012)
    events = []
    pre_head = 0
    for step, index in enumerate(row['moves']):
        obs = state.observe()
        if type(obs) is not Observation or obs.hand != state.hands[obs.seat]:
            raise ValueError('invalid input')
        ours = obs.seat % 2 == side
        if ours:
            choice, proof = actor.player.decide(obs)
            pre_head += int(not obs.order)
            if proof is not None:
                e = v7.event(obs, choice, proof)
                events.append(e)
                if not e['friend'] and e['base'] == 0 and choice:
                    examples.append(dict(seed=seed, level=level, side=side, step=step,
                                         seat=obs.seat, leader=obs.leader, counts=obs.counts,
                                         hand=show(obs.hand), target=decision(obs.target),
                                         take=decision(obs.moves[choice]), prediction=e['prediction'],
                                         order=row['order'], net=row['net']))
        else:
            choice = dz(obs)
            if funcs:
                check_features(obs, clients[obs.seat], funcs, dz, counters)
        if choice != index:
            raise ValueError(f'action mismatch {case} at {step}')
        if funcs:
            clone = permute(state, rng)
            alt = clone.observe()
            if alt != obs or (actor.player.decide(alt) != (choice, proof) if ours else dz(alt) != choice):
                raise ValueError('private hand permutation affected policy')
            if state.hands != clone.hands:
                counters['v7_private_swaps' if ours else 'dmc_private_swaps'] += 1
            for c in clients:
                funcs['received_message'](c, dict(curPos=obs.seat, curAction=external._message(obs.moves[index])))
        counters['verified_actions'] += 1
        state = state.play(index)
    if events != row['events'] or pre_head != row['pre_head']:
        raise ValueError('V7 evidence changed')
    order = state.order
    expected = (1 if order[0] % 2 == side else -1) * (4-order.index(order[0] ^ 2))
    if state.turn is not None or sorted(order) != [0, 1, 2, 3] or expected != row['net']:
        raise ValueError('bad finish')
    counters['verified_games'] += 1


def summarize(rows):
    result = run.summarize(rows)[PAIR]
    wins = [int(a['net'] > 0)+int(b['net'] > 0) for a, b in zip(rows[::2], rows[1::2], strict=True)]
    events = [e for row in rows for e in row['events']]
    changed = [e for e in events if e['base'] != e['choice']]
    result.update(wins=sum(wins), total_net=sum(row['net'] for row in rows),
                  both_loss_split_both_win=[wins.count(i) for i in range(3)],
                  eligible=len(events), changes=len(changed),
                  opponent_pass_to_take=sum(not e['friend'] and e['base'] == 0 for e in changed),
                  opponent_take_to_pass=sum(not e['friend'] and e['choice'] == 0 for e in changed),
                  partner_changes=sum(e['friend'] for e in changed))
    return result


def pilot_proof():
    trace, output = paths('pilot')
    obj = json.loads(output.read_text())
    if (obj['definition'] != identity() or obj['trace'] != run.digest(trace)
            or obj['checks']['verified_games'] != SCHEDULE['pilot'][1]*2):
        raise ValueError('pilot has not passed')
    return dict(definition=obj['definition'], pilot_report=run.digest(output))


def verify_lock():
    if json.loads(PROTOCOL.read_text())['lock'] != pilot_proof():
        raise ValueError('lock mismatch')


def audit(split, players):
    trace, _ = paths(split)
    counters = Counter()
    examples, rows = [], []
    funcs = reference() if split == 'pilot' else None
    for line, (seed, level) in zip(trace.read_text().splitlines(), schedule(split), strict=True):
        guard()
        block = json.loads(line)
        for row, case in zip(block['rows'], cases(seed, level), strict=True):
            replay(row, case, players, funcs, counters, examples)
            rows.append(row)
    stats = summarize(rows)
    if funcs and min(counters[k] for k in ['v7_private_swaps', 'dmc_private_swaps', 'dmc_action_rows']) < 1:
        raise ValueError('missing pilot evidence')
    if stats['opponent_pass_to_take'] != len(examples):
        raise ValueError('take audit mismatch')
    if split == 'test':
        stats['passed'] = stats['net']['ci95'][0] > 0 and stats['win']['ci95'][0] > .5
    return dict(checks=dict(counters), stats=stats, examples=examples)


def run_split(split, check_only=False):
    guard()
    definition = identity()
    trace, output = paths(split)
    if split == 'test':
        verify_lock()
    players = setup()
    if check_only:
        existing = json.loads(output.read_text())
        if existing['definition'] != definition or run.digest(trace) != existing['trace']:
            raise ValueError('trace or inputs changed')
        matched = json.loads(json.dumps(audit(split, players)))
        if any(existing[k] != v for k, v in matched.items()):
            raise ValueError('reported metrics changed')
        print('checked', split, matched['checks'])
        return
    if output.exists():
        raise FileExistsError('report exists')
    start = perf_counter()
    started = now()
    # Commit a complete two-game block per line. An interrupted run can
    # be resumed from the last full line without examining intermediate scores.
    with trace.open('x') as f:
        for i, (seed, level) in enumerate(schedule(split), 1):
            guard()
            rows = [v7.evaluate(case, players[0]) for case in cases(seed, level)]
            print(json.dumps(dict(rows=rows), separators=(',', ':'), allow_nan=False), file=f, flush=True)
            if i % 13 == 0:
                print(split, i, 'deals', round(perf_counter()-start, 3), flush=True)
    elapsed = perf_counter()-start
    begin = perf_counter()
    findings = audit(split, setup())
    if identity() != definition:
        raise ValueError('inputs changed during play')
    info = dict(started=started, finished=now(), wall_s=round(elapsed, 3),
                replay_s=round(perf_counter()-begin, 3), definition=definition,
                protocol=run.digest(PROTOCOL) if split == 'test' else None, trace=run.digest(trace),
                python=platform.python_version(), numpy=players[1].np.__version__,
                machine=platform.machine(), **findings)
    run.write_json(output, info)
    print(split, info['checks'], info['stats'])


if __name__ == '__main__':
    guard()
    if sys.argv[1:] == ['freeze']:
        if any(p.exists() for p in paths('test')):
            raise FileExistsError('test already started')
        run.write_json(PROTOCOL, dict(utc=now(), lock=pilot_proof()))
        print('locked', run.digest(PROTOCOL))
    elif sys.argv[1:] in (['pilot'], ['test']):
        run_split(sys.argv[1])
    elif len(sys.argv) == 3 and sys.argv[1] == 'check' and sys.argv[2] in SCHEDULE:
        run_split(sys.argv[2], check_only=True)
    else:
        raise SystemExit('choose pilot, freeze, test, check pilot or check test')
