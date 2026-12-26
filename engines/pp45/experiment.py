"""Reproduce the first-stage objective experiment, without external opponents."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from engines.pp45 import solve
from pp45.belief import sample_hands
from pp45.engine import deal, show
from pp45.endings import bomb_case
from pp45.oracle import one_card_values
from pp45.player import View, label

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OBJECTIVES = ('win','net','balanced')


def position(view):
    return dict(hand=show(view.hand), opponent_cards=view.opp_n, seat=view.seat,
                target=label(view.target) if view.target else None,
                history=[dict(seat=s,move=label(a)) for s,a in view.history])


def cases():
    yield 'constructed-bomb',None,None,View.from_state(bomb_case())
    rng = Random(230812)
    taken=0
    for seed in range(890000001,890001001):
        state=deal(seed)
        ply=0
        while state.winner is None:
            view=View.from_state(state)
            if view.opp_n==1 and 2<=len(view.hand)<=8 and len(view.actions)>1:
                yield f'one-{taken+1:03d}',seed,ply,view
                taken+=1
                break
            state=state.play(rng.choice(state.actions()))
            ply+=1
        if taken==64:return
    raise RuntimeError('Fewer than 64 eligible positions')


def run():
    exact=[];summary=Counter();evaluated=0
    for name,seed,ply,view in cases():
        reports={o:solve(view,o) for o in OBJECTIVES}
        prior=sample_hands(view.hand,1,view.history,view.seat)
        reference=one_card_values(view.hand,prior,view.target)
        assert all(abs(float(a.net)-reference[a.move])<1e-12 for a in reports['net'].actions)
        evaluated+=len(reference)
        selected={o:label(view.actions[r.choice]) for o,r in reports.items()}
        summary.update(cases=1,win_net_different=int(reports['win'].choice!=reports['net'].choice),
                       net_balanced_different=int(reports['net'].choice!=reports['balanced'].choice),
                       win_balanced_different=int(reports['win'].choice!=reports['balanced'].choice))
        exact.append(dict(id=name,seed=seed,ply=ply,public=position(view),choices=selected,
                          reports={o:r.as_dict() for o,r in reports.items()}))
    openings=[];opening_summary=Counter()
    for seed in range(890100001,890100017):
        view=View.from_state(deal(seed))
        reports={o:solve(view,o) for o in OBJECTIVES}
        identities=[[(a.index,a.net,a.win) for a in r.actions] for r in reports.values()]
        assert identities[0]==identities[1]==identities[2]
        for r in reports.values():
            assert all(r.actions[j].utility<=next(a.utility for a in r.actions if a.index==r.choice) for j in range(len(r.actions)))
        opening_summary.update(cases=1,win_net_different=int(reports['win'].choice!=reports['net'].choice),
                               net_balanced_different=int(reports['net'].choice!=reports['balanced'].choice),
                               win_balanced_different=int(reports['win'].choice!=reports['balanced'].choice))
        openings.append(dict(seed=seed,public=position(view),reports={o:r.as_dict() for o,r in reports.items()}))
    names=['engines/pp45/objectives.py','engines/pp45/experiment.py','engines/pp45/test_objectives.py',
           'projects/pp45/SHA256SUMS.json']
    return dict(protocol=dict(base_commit='498668b45c3b5ea801f3ff998a78f2e9cb60d5c2',
                             objective_definitions=dict(win='P(first out)',net='E(unsettled score)',balanced='E(unsettled score)+3*(2*P(first out)-1)'),
                             one_card_prior='equal mass per legal-history-compatible physical unseen card',
                             exact_cases='constructed bomb plus first eligible position per seeded random deal until 64 distinct deals',
                             exact_seeds=[890000001,890001000],policy_random_seed=230812,
                             openings=list(range(890100001,890100017)),
                             hashes={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in names}),
                exact_summary=dict(summary,net_action_values_checked_against_frozen_oracle=evaluated),
                opening_summary=dict(opening_summary),exact_cases=exact,opening_cases=openings,
                limitations=['Development diagnostics, not a strength promotion test.',
                             'Constructed example is reported separately and does not estimate frequency.',
                             'The three objectives share the same model and samples.',
                             'Sampled values apply to the frozen continuation policy and selected candidates.',
                             'Full PP45 optimality, hard timing budgets and human learning effects are untested.'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true',help='Recompute and compare without replacing the archive')
    parser.add_argument('--output',type=Path,default=HERE/'results.json')
    args=parser.parse_args()
    result=run()
    if args.check:
        if json.loads(args.output.read_text())!=result:raise ValueError('Experiment differs from saved results')
        print('Recomputed results agree')
    else:
        args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(exact=result['exact_summary'],opening=result['opening_summary']),ensure_ascii=False))


if __name__=='__main__':main()
