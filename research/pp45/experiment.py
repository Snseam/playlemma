"""Exhaustive fixed-leader PP45 subgames. No network or saved model needed."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import combinations
import json
from math import lcm
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'projects' / 'pp45'))
from pp45.engine import PASS, State, parse, show
from pp45.player import View


def deals(deck='33344567', hand=3):
    """Unordered physical hands, by rank pair. Seat 0 opens."""
    cards = parse(deck)
    counts = Counter()
    for a in combinations(range(len(cards)), hand):
        rest = [i for i in range(len(cards)) if i not in a]
        for b in combinations(rest, hand):
            hands = tuple(tuple(cards[i] for i in ids) for ids in (a, b))
            counts[State(hands)] += 1
    return counts


def prefixes(roots):
    """Exact mass of each public opener followed by a forced pass."""
    out = defaultdict(Counter)
    for root, weight in roots.items():
        moves = root.actions()
        for move in moves:
            s = root.play(move)
            if s.actions() == (PASS,):
                out[show(move.cards)][s.play(PASS).hands] += F(weight, len(moves))
    return out


def restart(hands, leader):
    # The shared prefix is fixed within a restart. Only the lead changes.
    scale = lcm(*(w.denominator for w in hands.values()))
    return {State(pair, leader): int(w * scale) for pair, w in hands.items()}


def card_code(move):
    return show(move.cards) or '-'


def key(v):
    # At most four cards per hand here. No two legal moves share a card string.
    history = ' '.join(f'{p}={card_code(m)}' for p, m in v.history)
    return f'{v.seat}/{show(v.hand)}/{v.opp_n}/{history}'


def encode(policy):
    return {key(v): {card_code(m): str(p) for m, p in zip(v.actions, row) if p}
            for v, row in policy.items()}


def probabilities(v, certificate):
    if len(v.actions) == 1:
        return (F(1),)
    actions = [card_code(m) for m in v.actions]
    weights = certificate[key(v)]
    if len(set(actions)) != len(actions) or set(weights) - set(actions):
        raise ValueError(f'illegal or ambiguous action at {key(v)}')
    row = tuple(F(weights.get(a, 0)) for a in actions)
    if min(row) < 0 or sum(row) != 1:
        raise ValueError(f'invalid probability at {key(v)}')
    return row


def audit(roots, certificate, goal):
    """Independent tree traversal. Entries are profile, lower BR, upper BR."""
    groups = defaultdict(list)
    rows = {}
    values = {}

    def walk(s, reach):
        if s.winner is not None:
            u = F(s.scores[0] if goal == 'net' else int(s.winner == 0))
            values[s] = (u, u, u)
            return
        v = View.from_state(s)
        if v not in rows:
            rows[v] = probabilities(v, certificate)
        children = tuple(s.play(m) for m in v.actions)
        groups[v].append((s, children, reach[v.seat]))
        for prob, child in zip(rows[v], children):
            # For responder p only chance and the other player's actions count.
            cf = list(reach)
            cf[1 - v.seat] *= prob
            walk(child, cf)

    for root, mass in roots.items():
        walk(root, (F(mass), F(mass)))
    if sum(len(v.actions) > 1 for v in rows) != len(certificate):
        raise ValueError('extra or colliding information set')
    terminals = len(values)
    for v in sorted(groups, key=lambda v: -len(v.history)):
        # Maximize for seat 0, minimize for seat 1, once per information set.
        br = 2 if v.seat == 0 else 1
        scores = [sum(mass * values[children[i]][br] for _, children, mass in groups[v])
                  for i in range(len(v.actions))]
        best = (max if v.seat == 0 else min)(range(len(scores)), key=scores.__getitem__)
        for s, children, _ in groups[v]:
            values[s] = tuple(
                values[children[best]][k] if k == br else
                sum(p * values[c][k] for p, c in zip(rows[v], children))
                for k in range(3)
            )
    value, lower, upper = (
        sum(w * values[s][k] for s, w in roots.items()) / sum(roots.values())
        for k in range(3)
    )
    if not lower <= value <= upper:
        raise ValueError('inconsistent response bounds')
    result = dict(value=value, lower=lower, upper=upper, rank_deals=len(roots),
                  nodes=len(values), terminals=terminals, infosets=len(groups),
                  decision_infosets=len(certificate))
    return result, {s: values[s][0] for s in roots}


def condition(roots, payoffs, goal, group):
    """Condition a single equilibrium profile on the observed private hand."""
    counts = defaultdict(lambda: [0, 0])
    totals = defaultdict(lambda: [F(), F()])
    for s, mass in roots.items():
        for player, hand in enumerate(s.hands):
            name = group(hand)
            counts[name][player] += mass
            u = payoffs[s]
            totals[name][player] += mass * (u if player == 0 else int(goal == 'win') - u)
    out = {}
    for name, (left, right) in counts.items():
        if left != right:
            raise ValueError('asymmetric deal')
        first, second = (v / left for v in totals[name])
        out[name] = dict(deals=left, first=first, second=second, gap=first - second)
    return out


def shape(hand):
    return {1: 'triple', 2: 'pair', 3: 'distinct'}[len(set(hand))]


def run(certificates, rebuild=False):
    checked = set()

    def solve(name, roots, goal):
        checked.add(name)
        if rebuild:
            from search import train
            certificates[name] = encode(train(roots, goal))
        report, payoffs = audit(roots, certificates[name], goal)
        # These are exact conclusions only if the two rational BRs coincide.
        if report['lower'] != report['upper']:
            raise ValueError(f'open bounds for {name}: {report}')
        return report, payoffs

    experiments = {}
    for deck, size in [('33344567', 3), ('3333445567', 4)]:
        roots = deals(deck, size)
        entry = dict(cards_each=size, physical_deals=sum(roots.values()))
        for goal in ('net', 'win'):
            data, payoffs = solve(f'{deck}/{goal}', roots, goal)
            data['by_hand'] = condition(roots, payoffs, goal, show)
            if size == 3:
                data['by_shape'] = condition(roots, payoffs, goal, shape)
            entry[goal] = data
        experiments[deck] = entry

    roots = deals()
    events = prefixes(roots)
    mass = sum(sum(r.values()) for r in events.values())
    control = dict(pass_probability=mass / sum(roots.values()), events={})
    for opener, hands in events.items():
        entry = dict(given_pass=sum(hands.values()) / mass)
        for goal in ('net', 'win'):
            keep, give = (solve(f'pass/{opener}/{goal}/{leader}', restart(hands, leader),
                                goal)[0] for leader in (0, 1))
            entry[goal] = dict(keep=keep, give=give, gap=keep['value'] - give['value'])
        control['events'][opener] = entry
    for goal in ('net', 'win'):
        means = {case: sum(e['given_pass'] * e[goal][case]['value']
                           for e in control['events'].values()) for case in ('keep', 'give')}
        control[goal] = dict(**means, gap=means['keep'] - means['give'])
    if set(certificates) != checked:
        raise ValueError('unexpected certificates')
    return dict(opening=experiments, control=control)


def render(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, indent=2, default=str) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rebuild', action='store_true',
                        help='train and replace both JSON files after exact verification')
    args = parser.parse_args()
    profiles = HERE / 'profiles.json'
    results = HERE / 'results.json'
    certificates = {} if args.rebuild else json.loads(profiles.read_text(encoding='utf8'))
    report = run(certificates, args.rebuild)
    if args.rebuild:
        profiles.write_text(render(certificates), encoding='utf8')
        results.write_text(render(report), encoding='utf8')
    elif results.read_text(encoding='utf8') != render(report):
        raise SystemExit('Stored results disagree with exact evaluation')
    for name, entry in report['opening'].items():
        print(name, 'net', entry['net']['value'], 'win', entry['win']['value'])
    for goal in ('net', 'win'):
        print('control', goal, 'gap', report['control'][goal]['gap'])
    print('Exact equilibrium certificates verified:', len(certificates))


if __name__ == '__main__':
    main()
