"""Post-test description of sealed decisions. No player or deal generator is invoked."""
from collections import Counter
from hashlib import sha256
import json
from math import isclose
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOCK = 'b22e3f66c3b80ec426fff45a804bc7c7235513fed00be9f6697fd87c44649102'


def digest(name):
    return sha256((HERE/name).read_bytes()).hexdigest()


def sign(x):
    return 'better' if x>0 else 'worse' if x<0 else 'tie'


def audit():
    report = json.loads((HERE/'test.json').read_text())
    seal = json.loads((HERE/'test.seal.json').read_text())
    paths = ['test.predictions.jsonl','test.outcomes.jsonl']
    if (not seal['sealed'] < report['label_start'] < report['finished']
            or not LOCK == digest('protocol.json') == seal['protocol'] == report['protocol']
            or seal['pilot'] != digest('pilot.json') or seal['split'] != 'test'
            or digest('test.seal.json') != report['seal'] or digest(paths[0]) != seal['forecasts']
            or digest(paths[1]) != report['outcomes']):
        raise ValueError('source files or sealing order changed')
    lines = [(HERE/p).read_text().splitlines() for p in paths]
    totals = {k:Counter() for k in ('base','selected')}
    rows = {k:Counter() for k in ('better','tie','worse')}
    agreement = {k:Counter() for k in ('all','selected_alternative','shadow')}
    samples = {}
    leads = {k:Counter() for k in ('base','selected','alternative')}
    for i, forecasts, outcomes in zip(range(91), *lines, strict=True):
        for side, pred, actual in zip((0,1),json.loads(forecasts),json.loads(outcomes),strict=True):
            for record in (pred,*actual.values()):
                if (record['seed'],record['level'],record['side']) != (86110001+i,2+i%13,side):
                    raise ValueError('unpaired deal')
            for who in totals:
                row = actual[who]
                order = row['order']
                steps = 4-order.index(order[0]^2)
                net = steps if order[0]%2 == side else -steps
                if net != row['net']:
                    raise ValueError('order and team points disagree')
                totals[who].update(head=int(net>0), net=net, games=1)
            base, selected = actual['base'], actual['selected']
            e = pred['event']
            if not e:
                if 'shadow' in actual or base['moves'] != selected['moves']:
                    raise ValueError('unexpected intervention')
                continue
            margin = sum(right[0]-left[0] for left,right in e['trials'])
            if (len(e['trials'])!=6 or e['margin'] != margin or ('shadow' in actual) != (margin<=0)
                    or e['choice'] != e['alternative' if margin>0 else 'base']):
                raise ValueError('selection and simulated direction disagree')
            alt = actual.get('shadow', selected)
            k = e['step']
            if (base['moves'][:k] != alt['moves'][:k] or alt['moves'][k] != e['alternative']
                    or base['moves'][k] != e['base'] or selected['moves'][k] != e['choice']
                    or (margin<=0 and selected['moves'] != base['moves'])):
                raise ValueError('wrong counterfactual branch')
            for name, row in (('base',base), ('selected',selected), ('alternative',alt)):
                owner = {e['seat']:'self', e['seat']^2:'partner', None:'terminal'}.get(row['next'],'opponents')
                leads[name][owner] += 1
            delta = alt['net']-base['net']
            label = sign(margin)
            rows[label].update([sign(delta)])
            rows[label].update(n=1, predicted_sum_six=margin, actual_sum=delta,
                               head_sum=int(alt['net']>0)-int(base['net']>0))
            category = ('both_tie' if not delta and not margin else
                        'simulation_only_tie' if not margin else 'actual_only_tie' if not delta else
                        'same_direction' if margin*delta>0 else 'opposite_direction')
            branch = 'shadow' if margin<=0 else 'selected_alternative'
            for group in ('all',branch):
                agreement[group][category] += 1
            samples.setdefault(label+'_'+sign(delta), dict(seed=pred['seed'], side=side, step=k,
                 seat=e['seat'], predicted=margin/6, v7=base['net'], alternative=alt['net']))
    result = report['results']
    for who, name in [('base','V7'),('selected','Team')]:
        for metric in ('net','head'):
            if not isclose(result['scores'][name][metric]['mean'],totals[who][metric]/182):
                raise ValueError('primary totals mismatch')
    if (leads != result['next_lead'] or sum(agreement['all'].values()) != result['changes']['offers']
            or sum(agreement['shadow'].values()) != result['shadow_games']
            or rows['better']['actual_sum'] != result['changes']['net_gain']
            or rows['worse']['actual_sum']+rows['tie']['actual_sum'] != result['changes']['rejected_net_minus_base']):
        raise ValueError('shadow or identity check failed')
    return dict(role='post-test description only; all differences are alternative minus V7',
                source=digest('test.json'),script=digest('direction.py'),totals=totals,
                predicted_rows_actual_columns=rows, agreement=agreement, next_lead=leads, examples=samples)


if __name__ == '__main__':
    print(json.dumps(audit(),indent=2,allow_nan=False))
