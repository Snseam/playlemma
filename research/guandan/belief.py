"""Public-history inference and paired counterfactual search over DanLM."""
from collections import defaultdict, Counter
import json
from pathlib import Path
from functools import lru_cache
from itertools import takewhile
from random import Random

from engines.guandan.endgame import unseen
from projects.guandan.cards import PASS, legal, wild
from projects.guandan.game import State
from .prefix import Prefix
from .guard import correct
from .allocation import Context, targets


@lru_cache(maxsize=1)
def parameters():
    import numpy as np
    path = Path(__file__).resolve().parents[2]/"benchmarks/guandan/belief/ranker.json"
    return {k: np.asarray(v, dtype=np.float32) for k, v in json.loads(path.read_text()).items()}


def prior(obs, worlds):
    import numpy as np
    p = parameters()
    log_score = np.zeros(len(worlds))
    for seat, size in enumerate(obs.counts):
        if seat == obs.seat or size > 12:
            continue
        context = Context.from_view(obs, seat)
        unique = {}
        idx = [unique.setdefault(h[seat], len(unique)) for h in worlds]
        x = np.asarray([context.features(h) for h in unique], dtype=np.float32)
        z = (x - p['mean']) / p['scale']
        logits = np.tanh(z @ p['w1'] + p['bias']) @ p['w2']
        log_score += logits[idx]
    return log_score


def options(obs, q, gap=1.0, count=3):
    best = int(q.argmax())
    order = q.argsort(kind='stable')[::-1]
    seen = set()
    chosen = []
    heart = wild(obs.level)
    for i in [best, *map(int, order)]:
        move = obs.moves[i]
        if q[best] - q[i] > gap:
            break
        key = (move.kind, move.rank, move.pair, move.cards.count(heart),
               tuple(c // 4 for c in move.cards))
        if key not in seen:
            chosen.append(i)
            seen.add(key)
        if len(chosen) == count:
            break
    return chosen


def samples(obs, budget):
    pool = list(unseen(obs))
    rng = Random(627781 + sum((i+1)*c for i, c in enumerate(obs.hand)))
    rows = Counter()
    for _ in range(budget):
        rng.shuffle(pool)
        offset = 0
        hands = []
        for seat, n in enumerate(obs.counts):
            if seat == obs.seat:
                hands.append(obs.hand)
            else:
                hands.append(tuple(sorted(pool[offset:offset+n])))
                offset += n
        rows[tuple(hands)] += 1
    return rows


def infer(obs, prefix, worlds, history_depth=4):
    """Likelihood proxy: penalize unsupported observed plays in each sample."""
    before = [target for target, _ in targets(obs)]
    penalty = defaultdict(float)
    requests, indices, selected, keys = [], [], [], []
    for seat in range(4):
        if seat == obs.seat:
            continue
        count = 0
        known = []
        options = list(dict.fromkeys(h[seat] for h in worlds))
        turns = [j for j, (p, _) in enumerate(obs.history) if p == seat]
        for j in reversed(turns[-history_depth:]):
            move = obs.history[j][1]
            known.extend(move.cards)
            if len(known) + obs.counts[seat] > 11:
                break
            for hand in options:
                if penalty[seat, hand] >= 2:
                    continue
                held = tuple(sorted((*hand, *known)))
                moves = legal(held, obs.level, before[j])
                if len(moves) == 1:
                    continue
                if len(moves) > 32 or count > 1800:
                    continue
                if any(len(m.cards) == len(held) for m in moves):
                    penalty[seat, hand] += 1.8
                    continue
                count += len(moves)
                indices.append(4 * prefix.pos[j] + seat)
                requests.append((held, moves))
                selected.append(moves.index(move))
                keys.append((seat, hand))
    if requests:
        vectors = prefix.vectors.transpose(0, 1).reshape(-1, prefix.vectors.shape[-1])
        for key, chosen, q in zip(keys, selected, prefix.scores(vectors, indices, requests), strict=True):
            gap = float(q.max() - q[chosen])
            if gap > 0.001:
                penalty[key] += min(gap, 1.25) + .25
    return [sum(penalty[s, hand] for s, hand in enumerate(hands)) for hands in worlds]


def play_out(obs, prefix, hands, indices, depth=3):
    """All counterfactuals use the same hidden samples and simulated public plays."""
    np = prefix.base.np
    values = np.empty((len(hands), len(indices)))
    active = {}
    passed = sum(1 for _ in takewhile(lambda row: row[1] == PASS, reversed(obs.history))) if obs.target else 0
    for wi, hand in enumerate(hands):
        root = State(hand, obs.seat, obs.level, target=obs.target, leader=obs.leader, passes=passed)
        for ai, choice in enumerate(indices):
            active[wi, ai] = root.play(choice)
    for d in range(depth+1):
        next_states = {}
        for key, s in active.items():
            while not s.order:
                moves = s.actions()
                if len(moves) == 1:
                    s = s.play(0)
                elif any(len(m.cards) == len(s.hands[s.turn]) for m in moves):
                    values[key] = 2 if s.turn % 2 == obs.seat % 2 else -2
                    break
                else:
                    next_states[key] = s
                    break
            if s.order:
                values[key] = 2 if s.order[0] % 2 == obs.seat % 2 else -2
        if not next_states:
            break
        qs = prefix.predict([s.observe() for s in next_states.values()])
        active = {}
        for (key, s), q in zip(next_states.items(), qs, strict=True):
            if d == depth:
                values[key] = float(q.max()) * (1 if s.turn % 2 == obs.seat % 2 else -1)
            else:
                active[key] = s.play(int(q.argmax()))
    return values


def search(base, obs, indices, budget=112, simulations=10, history_depth=6, depth=5):
    np = base.np
    with base.torch.inference_mode():
        worlds = samples(obs, budget)
        all_hands = list(worlds)
        scores = prior(obs, worlds)
        ranks = (-scores).argsort(kind='stable')[:32]
        shortlist = [all_hands[i] for i in ranks]
        prefix = Prefix(base, obs)
        penalties = np.asarray(infer(obs, prefix, shortlist, history_depth))
        joint = scores[ranks] * .44 - penalties * 2
        order = (-joint).argsort(kind="stable")[:simulations]
        chosen = [shortlist[i] for i in order]
        weight = np.exp(joint[order] - joint.max()) * [worlds[w] for w in chosen]
        weight /= weight.sum()
        values = play_out(obs, prefix, chosen, indices, depth)
        estimate = weight @ values
    return dict(scores=estimate.tolist(), cost=float(penalties.min()),
                effective=float(1/(weight@weight)), sample_values=values.tolist(), weights=weight.tolist())


def eligible(obs):
    return (not obs.order and not obs.tribute and not obs.resisted and len(obs.moves) > 1
            and len(obs.hand) <= 12 and sum(obs.counts) - len(obs.hand) <= 22
            and not any(len(m.cards) == len(obs.hand) for m in obs.moves))


def decision(base, obs, q):
    """Research V6: return a choice plus replayable intervention evidence."""
    proposal = int(q.argmax())
    if not eligible(obs) or abs(q[proposal]) > 2.6:
        return correct(obs, proposal), None
    indices = options(obs, q)
    if len(indices) < 2:
        return proposal, None
    details = search(base, obs, indices)
    # Anchor the noisy rollout to the original action-value estimate.
    scores = base.np.asarray(details["scores"])
    delta = scores - scores[0] - 1.5 * (q[proposal] - q[indices])
    best = int(delta.argmax())
    action = indices[best] if delta[best] > .25 else proposal
    return action, dict(indices=indices, q=q[indices].tolist(), margin=float(delta[best]),
                        **{k: details[k] for k in ("scores", "effective", "cost")})


class Player:
    """Independent-deal, noncommercial research policy. No live State parameter."""
    def __init__(self, base):
        self.base = base

    def __call__(self, obs):
        if len(obs.moves) == 1:
            return 0
        q = self.base.forward(*self.base.inputs(obs))
        return decision(self.base, obs, q)[0]
