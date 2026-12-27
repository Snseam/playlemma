"""One row per matched deal, including both seats and untouched games."""
from collections import Counter

import numpy as np


def owner(seat, lead):
    if lead is None:
        return 'terminal'
    return 'self' if seat == lead else 'partner' if seat ^ 2 == lead else 'opponents'


def summarize(predictions, outcomes):
    changes, simulated, timings = Counter(), Counter(), Counter()
    leads = {name: Counter() for name in ('base', 'alternative', 'selected')}
    latency, groups, examples = [], [], {}
    for predicted, observed in zip(predictions, outcomes, strict=True):
        group = np.zeros(6)
        for pred, actual in zip(predicted, observed, strict=True):
            e = pred['event']
            base, selected = actual['base'], actual['selected']
            a, b = base['net'], selected['net']
            group += [a, a>0, b, b>0, b-a, int(b>0)-int(a>0)]
            timings['screen_ns'] += pred['screen_ns']
            for name in ('base', 'selected'):
                game = actual[name]
                timings[name+'_ns'] += game['policy_ns'][0]
                timings[name+'_decisions'] += game['decisions'][0]
                timings['DMC_ns'] += game['policy_ns'][1]
                timings['DMC_decisions'] += game['decisions'][1]
            if not e:
                continue
            changes['offers'] += 1
            changes['tied'] += int(e['margin'] == 0)
            latency.append(pred['search_ns']/1e6)
            for trial in e['trials']:
                for i, name in enumerate(('base','alternative')):
                    net, lead, steps = trial[i]
                    simulated[name+'_net'] += net
                    simulated['games'] += 1
                    simulated['actions'] += steps
                    simulated[name+'_'+owner(e['seat'], lead)] += 1
            alt = actual.get('shadow', selected)
            for name, row in [('base',base), ('alternative',alt), ('selected',selected)]:
                leads[name][owner(e['seat'],row['next'])] += 1
            changes['alternative_net_minus_base'] += alt['net']-a
            if e['choice'] == e['base']:
                changes['rejected'] += 1
                changes['rejected_net_minus_base'] += alt['net']-a
                continue
            changes['changed'] += 1
            changes['net_gain'] += b-a
            changes['head_gained'] += int(b>0 and a<0)
            changes['head_lost'] += int(a>0 and b<0)
            direction = 'gain' if b > a else 'loss' if b < a else 'same'
            changes[direction] += 1
            examples.setdefault(direction, dict(seed=pred['seed'], side=pred['side'], step=e['step'],
                    base=a, selected=b, base_next=base['next'], selected_next=selected['next'],
                    simulated_margin=e['margin']/len(e['trials']), seat=e['seat']))
        groups.append(group/2.)
    table = np.array(groups)
    n = len(groups)
    weights = np.random.default_rng(12341).multinomial(n,[1/n]*n,size=4000)
    low, high = np.quantile(weights@table/n,[.025,.975],axis=0)
    metrics = [dict(mean=float(m), ci95=[float(l),float(h)]) for m,l,h in
               zip(table.mean(axis=0),low,high,strict=True)]
    scores = {name:dict(net=metrics[i*2], head=metrics[i*2+1])
              for i,name in enumerate(('V7','Team','Team_minus_V7'))}
    count = changes['changed']
    cost = dict(search_ms=sum(latency), screen_ms=timings['screen_ns']/1e6,
                mean_ms_per_offer=float(np.mean(latency)) if latency else None,
                p95_ms_per_offer=float(np.quantile(latency,.95)) if latency else None,
                total_search_ms_per_change=sum(latency)/count if count else None,
                total_extra_ms_per_change=(sum(latency)+timings['screen_ns']/1e6)/count if count else None,
                net_per_change=changes['net_gain']/count if count else None,
                policy_us_without_search={p:timings[p+'_ns']/timings[p+'_decisions']/1000
                                          for p in ('base','selected','DMC')})
    return dict(deals=n, games=4*n, shadow_games=changes['rejected'], scores=scores,
                primary_pass=metrics[4]['ci95'][0]>0, changes=dict(changes),
                next_lead=leads, simulated=dict(simulated), cost=cost, examples=examples)
