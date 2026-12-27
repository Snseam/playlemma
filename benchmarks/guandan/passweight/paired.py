"""Single bounded pass-history weighting of six shared V7 rollout pairs."""
from collections import Counter
from hashlib import sha256
from random import Random
from time import perf_counter_ns

import numpy as np

from benchmarks.guandan.dmc import match as dmc
from benchmarks.guandan.firstkeep import arena as first
from benchmarks.guandan.teamlead.arena import replay_history
from projects.guandan.cards import BOMBS, PASS, legal
from projects.guandan.game import State, deal
from research.guandan import continuation, teamlead

MODELS = ('uniform','history')


def evidence(root):
    """Replay the public prefix using the simulated residual hands only."""
    hands = [list(hand) for hand in root.hands]
    for seat, move in root.history:
        hands[seat].extend(move.cards)
    actor = root.history[0][0] if root.history else root.turn
    state = State(tuple(tuple(sorted(h)) for h in hands),actor,root.level,root.levels)
    passes = []
    for seat, move in root.history:
        if state.turn != seat:
            raise ValueError('incompatible history')
        actions = state.actions()
        if (move == PASS and seat%2 != root.turn%2 and state.leader%2 == root.turn%2
                and state.target.kind not in BOMBS):
            passes.append(int(any(a != PASS and a.kind not in BOMBS for a in actions)))
        state = state.play(actions.index(move))
    if state != root:
        raise ValueError('not the public prefix')
    return [min(6,len(passes)),sum(passes[-6:])]


def reverse_check(root):
    """Second computation from the residual hand, restoring the cards played since each pass."""
    cards = [list(hand) for hand in root.hands]
    count = available = 0
    for i in range(len(root.history)-1,-1,-1):
        seat,move = root.history[i]
        cards[seat].extend(move.cards)
        if move!=PASS or seat%2==root.turn%2:
            continue
        leader,target = next((s,m) for s,m in reversed(root.history[:i]) if m!=PASS)
        if leader%2==root.turn%2 and target.kind not in BOMBS:
            count += 1
            replies = legal(tuple(sorted(cards[seat])),root.level,target)
            available += any(r.kind==target.kind for r in replies)
            if count==6:
                break
    return [count,available]


def simulate(obs, players):
    v7 = players[0]
    base = v7(obs)
    alt,_ = continuation.choose(obs,base)
    if alt == base:
        raise ValueError('same action')
    worlds = list(teamlead.worlds(obs))
    start = perf_counter_ns()
    counts = [evidence(root) for root in worlds]
    if len({n for n,_ in counts})!=1:
        raise ValueError('eligible pass count must be public')
    raw = [2**(3-min(k,3)) for _,k in counts]
    ess = sum(raw)**2/sum(w*w for w in raw)
    fallback = ('no_pass' if not counts[0][0] else 'flat' if len(set(raw))==1
                else 'low_ess' if ess<3 else 'weighted')
    weights = raw if fallback=='weighted' else [1]*6
    extra = perf_counter_ns()-start
    record = sha256()

    def policy(view):
        idx = v7(view)
        record.update(idx.to_bytes(4,'little'))
        return idx

    start = perf_counter_ns()
    trials = [[teamlead.finish(root,a,policy) for a in (base,alt)] for root in worlds]
    common = perf_counter_ns()-start
    result = dict(public=teamlead.key(obs),seat=obs.seat,step=len(obs.history),base=base,
                  alternative=alt,counts=counts,raw=raw,weights=weights,status=fallback,raw_ess=ess,
                  ess=sum(weights)**2/sum(w*w for w in weights),moves=record.hexdigest(),trials=trials)
    for name,ws in zip(MODELS,([1]*6,weights),strict=True):
        numerator = sum(w*(b[0]-a[0]) for w,(a,b) in zip(ws,trials,strict=True))
        result[name] = dict(prediction=numerator/sum(ws),choice=alt if numerator>0 else base)
    return result,dict(uniform=common,history=common+extra)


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
    for root,expected in zip(teamlead.worlds(obs),e['counts'],strict=True):
        replay_history(root)
        if reverse_check(root)!=expected:
            raise ValueError('independent pass reconstruction failed')
        checks['world_histories'] += 1
    for trial in e['trials']:
        checks['simulation_games'] += len(trial)
        checks['simulation_actions'] += sum(item[2] for item in trial)


def summarize(schedule,predictions,actual,players):
    rng = Random(3272)
    checks,flags = Counter(),Counter()
    direction = {name:Counter() for name in MODELS}
    times = {name:[] for name in MODELS}
    table,raw,used = [],[],[]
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
                raw.append(e['raw_ess'])
                used.append(e['ess'])
                flags[e['status']] += 1
                flags['prediction_changed'] += int(e['uniform']['prediction']!=e['history']['prediction'])
                actual_delta = alt-base
                flags['actual_tie'] += int(actual_delta==0)
                flags['disagree'] += int(e[MODELS[0]]['choice']!=e[MODELS[1]]['choice'])
                for j,name in enumerate(MODELS):
                    times[name].append(pred['search_ns'][name]/1e6)
                    diff = e[name]['prediction']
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
    ess = {k:dict(min=float(min(v)),mean=float(np.mean(v)),median=float(np.median(v)))
           for k,v in [('raw',raw),('used',used)]}
    return dict(ess=ess,deals=n,assignments=n*2,triggers=m,untriggered=n*2-m,checks=dict(checks),
                paired_draws=len(valid),mse=mse,passed=mse['difference']['ci95'][1]<0,
                flags=dict(flags),direction=direction,all_games=scores,timings=timings)
