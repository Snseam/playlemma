"""One unconditional override per team and deal. No hidden inputs or rollouts."""
from collections import Counter
from random import Random
from time import perf_counter_ns

import numpy as np

from benchmarks.guandan import run
from benchmarks.guandan.dmc import match as dmc
from projects.guandan.game import deal
from research.guandan import continuation

PAIRS = ['V7-DanZero','Once-DanZero']


class Once:
    def __init__(self, v7):
        self.v7 = v7
        self.event = None
        self.screen_ns = 0

    def __call__(self, obs):
        base = self.v7(obs)
        if self.event is not None or obs.order or obs.target is not None:
            return base
        start = perf_counter_ns()
        choice, _ = continuation.choose(obs,base)
        self.screen_ns += perf_counter_ns()-start
        if choice != base:
            self.event = dict(step=len(obs.history), seat=obs.seat, base=base, choice=choice)
        return choice


def play(case, v7):
    agent = Once(v7)
    run.PLAYERS['Once'] = agent
    row = run.game(*case)
    return dict(**row, event=agent.event, screen_ns=agent.screen_ns)


def verify(row, case, players, checks, rng):
    pair, seed, level, side = case
    v7, dz = players
    if ((row['pair'],row['seed'],row['level'],row['side']) != case
            or min(row['policy_ns']) <= 0 or row['screen_ns'] < 0):
        raise ValueError('wrong case or timing')
    state = deal(seed,level)
    event = None
    decisions = [0,0]
    for step, action in enumerate(row['moves']):
        obs = state.observe()
        team = (obs.seat%2)^side
        decisions[team] += 1
        expected = dz(obs) if team else v7(obs)
        if not team and pair == PAIRS[1] and event is None and not obs.order and obs.target is None:
            checks['screened'] += 1
            choice, proof = continuation.choose(obs,expected)
            if choice != expected:
                clone = dmc.permute(state,rng)
                alt = clone.observe()
                if (clone.hands == state.hands or alt != obs or v7(alt) != expected
                        or continuation.choose(alt,v7(alt)) != (choice,proof)):
                    raise ValueError('hidden swap changed proposal')
                if proof['reason']!='keep' or not proof['valid'] or not obs.moves[choice].cards:
                    raise ValueError('missing Keep certificate')
                checks['changed_swaps'] += 1
                event = dict(step=step, seat=obs.seat, base=expected, choice=choice)
                expected = choice
        if expected != action:
            raise ValueError('policy mismatch or extra intervention')
        state = state.play(action)
    if (row['event'] != event or state.turn is not None or row['order'] != list(state.order)
            or row['decisions'] != decisions or row['net'] != state.scores[side]):
        raise ValueError('incorrect event, order, decisions or score')
    checks.update(games=1, actions=len(row['moves']))


def audit(blocks, schedule, players):
    groups, counts, results, costs, examples = [], Counter(), Counter(), Counter(), {}
    rng = Random(7231)
    for block, cases in zip(blocks,schedule,strict=True):
        dmc.guard()
        for row, case in zip(block,cases,strict=True):
            verify(row,case,players,counts,rng)
            for j, name in enumerate(row['pair'].split('-')):
                costs[name+'_ns'] += row['policy_ns'][j]
                costs[name+'_actions'] += row['decisions'][j]
            costs['screen_ns'] += row['screen_ns']
        totals = np.zeros(6,dtype=int)
        for a,b in zip(block[:2],block[2:],strict=True):
            x,y = a['net'],b['net']
            totals += [x,x>0,y,y>0,y-x,int(y>0)-int(x>0)]
            e = b['event']
            if not e:
                if a['moves'] != b['moves']:
                    raise ValueError('changed without disagreement')
                continue
            k = e['step']
            if (a['moves'][:k] != b['moves'][:k] or a['moves'][k] != e['base']
                    or b['moves'][k] != e['choice'] or e['choice'] == e['base']):
                raise ValueError('not the first divergence')
            reason = 'gain' if y>x else 'loss' if y<x else 'equal'
            results[reason] += 1
            results.update(changes=1, head_gained=int(y>0>x), head_lost=int(x>0>y))
            examples.setdefault(reason, dict(seed=b['seed'],side=b['side'],event=e,v7=x,once=y))
        groups.append(totals)
    n = len(groups)
    if results['changes'] != counts['changed_swaps']:
        raise ValueError('unverified intervention')
    # All four outcomes stay together, including identical paths.
    table = np.asarray(groups)
    sums = table.sum(axis=0)
    draws = np.random.default_rng(12341).multinomial(n,[1/n]*n,size=4000)
    lo,hi = np.quantile(draws@table/(2*n),[.025,.975],axis=0)
    metrics = [dict(total=int(s),mean=float(s/(2*n)),ci95=[float(l),float(h)])
               for s,l,h in zip(sums,lo,hi,strict=True)]
    scores = {name:dict(net=metrics[2*i],head=metrics[2*i+1])
              for i,name in enumerate(('V7','Once','Once_minus_V7'))}
    timing = {p:costs[p+'_ns']/costs[p+'_actions']/1000 for p in ('V7','Once','DanZero')}
    return dict(deals=n, scores=scores, checks=dict(counts), changes=dict(results),
                change_rate=results['changes']/(2*n), policy_us=timing, screen_ms=costs['screen_ns']/1e6,
                examples=examples, lower_bound_above_zero=metrics[4]['ci95'][0]>0)
