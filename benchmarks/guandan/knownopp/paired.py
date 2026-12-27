"""Keep the public prefix, allocation, alternative and continuation horizon fixed."""
from collections import Counter
from hashlib import sha256
from random import Random
from time import perf_counter_ns

import numpy as np

from benchmarks.guandan.dmc import match as dmc
from benchmarks.guandan.firstkeep import arena as first
from benchmarks.guandan.teamlead.arena import replay_history
from projects.guandan.game import deal
from research.guandan import continuation, teamlead

MODELS = ('all_v7','known_dmc')


def simulate(obs, players):
    v7, dz = players
    base = v7(obs)
    alt, _ = continuation.choose(obs,base)
    if alt == base:
        raise ValueError('no alternative')
    side = obs.seat % 2
    # The two experiments iterate over the very same immutable State instances.
    worlds = list(teamlead.worlds(obs))
    result = dict(public=teamlead.key(obs), seat=obs.seat, step=len(obs.history),
                  base=base, alternative=alt)
    ns = {}
    for name, opponent in zip(MODELS,(v7,dz),strict=True):
        record = sha256()

        def policy(view):
            index = (v7 if view.seat%2==side else opponent)(view)
            record.update(index.to_bytes(4,'little'))
            return index

        start = perf_counter_ns()
        trials = [[teamlead.finish(root,a,policy) for a in (base,alt)] for root in worlds]
        ns[name] = perf_counter_ns()-start
        margin = sum(b[0]-a[0] for a,b in trials)
        result[name] = dict(trials=trials,margin=margin,choice=alt if margin>0 else base,
                            moves=record.hexdigest())
    return result,ns


def forecast(case, players):
    seed,level,side = case
    state = deal(seed,level)
    e,ns = None,{}
    while not state.order:
        obs = state.observe()
        team = (obs.seat%2)^side
        action = players[team](obs)
        if not team and obs.target is None and continuation.choose(obs,action)[0]!=action:
            e,ns = simulate(obs,players)
            break
        state = state.play(action)
    return dict(seed=seed,side=side,level=level,event=e,search_ns=ns)


def labels(case, players):
    # Always resolve both actual branches from scratch, independent of prediction.
    return [first.play((pair,*case),players[0]) for pair in first.PAIRS]


def verify(case,pred,rows,players,checks,rng):
    if (pred['seed'],pred['level'],pred['side']) != case:
        raise ValueError('unpaired prediction')
    for pair,row in zip(first.PAIRS,rows,strict=True):
        first.verify(row,(pair,*case),players,checks,rng)
    base,alt = rows
    e = pred['event']
    if not e:
        if alt['event'] or base['moves']!=alt['moves'] or pred['search_ns']:
            raise ValueError('unexpected divergence')
        return
    k = e['step']
    if (alt['event']!=dict(step=k,seat=e['seat'],base=e['base'],choice=e['alternative'])
            or base['moves'][:k]!=alt['moves'][:k] or base['moves'][k]!=e['base']
            or alt['moves'][k]!=e['alternative']):
        raise ValueError('wrong first intervention')
    state = deal(*case[:2])
    for action in base['moves'][:k]:
        state = state.play(action)
    clone = dmc.permute(state,rng)
    obs = clone.observe()
    if (clone.hands==state.hands or obs!=state.observe() or simulate(obs,players)[0]!=e):
        raise ValueError('hidden permutation changed simulation or action digest')
    checks['prediction_swaps'] += 1
    for root in teamlead.worlds(obs):
        replay_history(root)
        checks['world_histories'] += 1
    for name in MODELS:
        for trial in e[name]['trials']:
            checks['simulation_games'] += len(trial)
            checks['simulation_actions'] += sum(item[2] for item in trial)


def summarize(schedule,predictions,actual,players):
    rng = Random(3272)
    checks,flags = Counter(),Counter()
    direction = {name:Counter() for name in MODELS}
    times = {name:[] for name in MODELS}
    table = []
    for blocks in zip(schedule,predictions,actual,strict=True):
        dmc.guard()
        sums = np.zeros(12)
        for case,pred,rows in zip(*blocks,strict=True):
            verify(case,pred,rows,players,checks,rng)
            base,alt = [row['net'] for row in rows]
            e = pred['event']
            choices = [base,base]
            if e:
                sums[0] += 1
                actual_delta = alt-base
                flags['actual_tie'] += int(actual_delta==0)
                flags['disagree'] += int(e[MODELS[0]]['choice']!=e[MODELS[1]]['choice'])
                for j,name in enumerate(MODELS):
                    times[name].append(pred['search_ns'][name]/1e6)
                    diff = e[name]['margin']/teamlead.WORLDS
                    sums[1+j] += (diff-actual_delta)**2
                    line = direction[name]
                    line['changed'] += int(diff>0)
                    line['forecast_ties'] += int(diff==0)
                    if diff>0:
                        choices[j] = alt
                    key = ('both_tie' if diff==actual_delta==0 else 'forecast_only_tie' if diff==0
                           else 'actual_only_tie' if actual_delta==0 else 'same' if diff*actual_delta>0
                           else 'opposite')
                    line[key] += 1
            x,y = choices
            sums[4:] += [base,base>0,x,x>0,y,y>0,y-x,int(y>0)-int(x>0)]
        sums[3] = sums[2]-sums[1]
        table.append(sums)
    n = len(table)
    table = np.array(table)
    total = table.sum(axis=0)
    m = int(total[0])
    if not m or checks['prediction_swaps']!=m or checks['world_histories']!=6*m:
        raise ValueError('missing predictions or public histories')
    draws = np.random.default_rng(12341).multinomial(n,[1/n]*n,size=4000) @ table
    valid = draws[draws[:,0]>0]

    def metric(col):
        if col<=3:
            vals,scale = valid[:,col]/valid[:,0],m
        else:
            vals,scale = draws[:,col]/(2*n),2*n
        return dict(mean=float(total[col]/scale),ci95=np.quantile(vals,[.025,.975]).tolist())

    mse = {k:metric(i) for i,k in enumerate((*MODELS,'difference'),1)}
    scores = {k:dict(net=metric(4+2*i),head=metric(5+2*i))
              for i,k in enumerate(('V7',*MODELS,'difference'))}
    timings = {k:dict(mean_ms=float(np.mean(t)),p95_ms=float(np.quantile(t,.95))) for k,t in times.items()}
    return dict(deals=n,assignments=n*2,triggers=m,untriggered=n*2-m,checks=dict(checks),
                paired_draws=len(valid),mse=mse,passed=mse['difference']['ci95'][1]<0,
                flags=dict(flags),direction=direction,all_games=scores,timings=timings)
