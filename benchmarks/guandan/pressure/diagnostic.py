"""Frozen public predictors and an offline labeler for Keep's renewed lead."""
from collections import Counter
from math import comb, log1p

import numpy as np

from engines.guandan.endgame import unseen
from projects.guandan.cards import PASS, power, wild
from projects.guandan.game import Observation

KINDS = ['single', 'pair', 'triple', 'house', 'pairs', 'triples', 'straight']
EXTRA = ['blocking_groups', 'lower_responses', 'quad_groups', 'own_leads_left']
RULE = dict(kinds=KINDS, extra=EXTRA, ridge=12., iterations=25,
            model='ridge logistic failure, unpenalized intercept; continuous predictors standardized on fit',
            expectation='uniform split of unseen physical cards given public sizes; log1p expected opponent '
                        'same-kind replies at/above strongest certificate and below it, rank quads, '
                        'and raw free leads after proposed play plus reserved bomb count',
            unsupported='use type-only model outside singles, pairs and triples',
            denominator='all Keep changes including uncontested and terminal; secondary first per game',
            success='same seat played a certified reply and leads the next trick',
            reasons=['terminal','retaken','unopposed','rebeaten','partner','other_reply',
                     'declined','forced','only_other','no_turn'],
            primary='holdout mean squared failure error: public minus type-only, paired deal CI upper < 0')


def features(obs: Observation, event):
    m = obs.moves[event['choice']]
    if type(obs) is not Observation or obs.target or obs.order or m.kind not in KINDS:
        raise ValueError('not a permitted lead')
    cards = unseen(obs)
    counts = Counter(c//4 for c in cards if c != wild(obs.level))
    hearts = cards.count(wild(obs.level))
    opponents = [obs.counts[obs.seat ^ j] for j in (1,3)]

    def weight(k):
        return sum(comb(n,k) for n in opponents)/comb(len(cards),k) if len(cards) >= k else 0.

    size = len(m.cards)
    low = m.strength(obs.level)[1]
    high = max(obs.moves[i].strength(obs.level)[1] for i in event['valid'])
    blocking = below = quads = 0
    for rank in range(2,17):
        strength = power(rank, obs.level)
        available = counts[rank] + (hearts if rank <= 14 else 0)
        if rank <= 14:
            quads += comb(available,4)
        if size <= 3 and strength > low:
            # With two wilds, different rank declarations are counted separately.
            n = comb(available,size) if size > 1 else counts[rank]+hearts*(rank == obs.level)
            if strength >= high:
                blocking += n
            else:
                below += n
    return dict(kind=m.kind, x=[log1p(blocking*weight(size)), log1p(below*weight(size)),
                                log1p(quads*weight(4)), event['after'] + event['bombs']])


def outcome(frames, moves, start, stop, event):
    """Use future public actions for the ground truth only, never as features."""
    seat = event['seat']
    replies = {frames[start].actions()[i] for i in event['valid']}
    flags = Counter()
    for i in range(start+1, stop):
        state, move = frames[i], moves[i]
        if state.turn == seat:
            if move in replies:
                flags['played'] += 1
            elif move != PASS:
                flags['other_reply'] += 1
            elif state.leader % 2 != seat % 2:
                legal = state.actions()
                if replies.intersection(legal):
                    flags['declined'] += 1
                elif len(legal) == 1:
                    flags['forced'] += 1
                else:
                    flags['only_other'] += 1
        elif move != PASS:
            flags['challenged'] += 1
            if flags['played']:
                flags['overcalled'] += 1
    nxt = frames[stop].turn if stop < len(frames) else None
    if nxt is None:
        reason = 'terminal'
    elif nxt == seat and flags['played']:
        reason = 'retaken'
    elif not flags['challenged']:
        reason = 'unopposed'
    elif flags['played'] and flags['overcalled']:
        reason = 'rebeaten'
    elif nxt == seat ^ 2:
        reason = 'partner'
    else:
        reason = next((s for s in ('other_reply','declined','forced','only_other') if flags[s]), 'no_turn')
    return dict(reason=reason, failed=int(reason != 'retaken'), flags=dict(flags), next_seat=nxt)


def design(items, extra):
    return np.array([[1., *[int(t['kind'] == k) for k in KINDS],
                      *(t['x'] if extra else [])] for t in items], dtype=float)


def fit(items, extra):
    train = [t for t in items if not extra or t['kind'] in KINDS[:3]]
    x = design(train, extra)
    y = np.array([t['failed'] for t in train], dtype=float)
    mu, scale = np.zeros(x.shape[1]), np.ones(x.shape[1])
    if extra:
        cols = slice(-len(EXTRA), None)
        mu[cols], scale[cols] = x[:,cols].mean(0), x[:,cols].std(0)
        scale[scale < 1e-8] = 1.
    x = (x-mu)/scale
    beta = np.zeros(x.shape[1])
    penalty = RULE['ridge']*np.eye(len(beta))
    penalty[0,0] = 0.
    for _ in range(RULE['iterations']):
        p = 1/(1+np.exp(-x@beta))
        h = (x.T * (p*(1-p))) @ x + penalty
        beta -= np.linalg.solve(h, x.T@(p-y) + penalty@beta)
    return dict(n=len(train), weights=beta.tolist(), mean=mu.tolist(), scale=scale.tolist())


def predictions(items, model, extra):
    x = (design(items, extra) - model['mean'])/model['scale']
    return (1/(1+np.exp(-x@model['weights']))).tolist()
