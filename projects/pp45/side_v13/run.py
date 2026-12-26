"""Run from pp45-lab with python3 -B -m side_v13.run."""
from hashlib import sha256
from pathlib import Path
import json
from pp45.player import label
from pp45.engine import show
from v12.deep import choose, HASH
from .endgame import Game, prefix

HERE = Path(__file__).resolve().parent
SEEDS = [746000000+x for x in (3, 20, 23, 27, 30, 47, 49, 53, 61, 73, 75, 76, 78, 82, 83, 84)]


def serialize(g, plans):
    entries = []
    for p, player in enumerate(g.players):
        for view, (parent, ids) in player.info.items():
            x = plans[p]
            if x[parent] <= 0:
                continue
            entries.append([p,show(view.hand),[label(m) for _,m in view.history[len(g.history):]],
                            [label(m) for m in view.actions],list(x[list(ids)]/x[parent])])
    return entries


def evaluate(seed, rounds=256):
    h = prefix(seed)
    g = Game(h)
    fixed = [p.policy(choose) for p in g.players]
    out = dict(seed=seed,history=[[p,label(m)] for p,m in h],leader=1-h[-1][0],
               sizes=[15-sum(len(m.cards) for i,m in h if i==p) for p in (0,1)],
               types=g.count, physical=g.weight, infos=[len(p.info) for p in g.players])
    policies = {}
    for goal, key in enumerate(('net','sign')):
        audit = g.audit(fixed,goal)
        policy, curve = g.train(goal,rounds,fixed)
        _, cfr = g.train(goal,rounds)
        achieved = curve[rounds]
        if any(a>b+1e-9 for a,b in zip(achieved,audit['br_gain'])):
            raise ValueError('learned policy beats exact BR')
        out[key] = dict(deep=audit, trained=curve, equilibrium=cfr)
        policies[key] = serialize(g, policy)
    raw = json.dumps(policies,ensure_ascii=False,separators=(',',':')).encode()
    out['trained_sha256'] = sha256(raw).hexdigest()
    (HERE/f'{seed}.json').write_bytes(raw)
    return out


def main():
    out = dict(protocol=HASH, scope='PP45 conditional on public legality only, fresh continuation ranges',
               rounds=256, seeds=SEEDS, cases=[])
    for seed in SEEDS:
        case=evaluate(seed)
        out['cases'].append(case)
        print(seed,case['sizes'],case['types'],case['net']['deep']['nashconv'],
              case['net']['equilibrium'][256]['nashconv'],flush=True)
        (HERE/'results.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':
    main()
