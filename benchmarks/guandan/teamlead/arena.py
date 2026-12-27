"""Two-phase paired arena. Only the referee knows a deal's seed and private hands."""
from collections import Counter
from random import Random
from time import perf_counter_ns

from benchmarks.guandan import run
from benchmarks.guandan.dmc import match as dmc
from projects.guandan.cards import DECK
from projects.guandan.game import State, deal
from research.guandan import continuation, teamlead


def forecast(case, players):
    """Stop the prefix at the first disagreement or the end of eligibility."""
    seed, level, side = case
    v7, dz = players
    state = deal(seed, level)
    event = None
    screen_ns = search_ns = 0
    while not state.order:
        obs = state.observe()
        ours = obs.seat%2 == side
        idx = v7(obs) if ours else dz(obs)
        if ours and obs.target is None:
            start = perf_counter_ns()
            alt, _ = continuation.choose(obs, idx)
            screen_ns += perf_counter_ns()-start
            if alt != idx:
                start = perf_counter_ns()
                event = teamlead.compare(obs, v7)
                search_ns = perf_counter_ns()-start
                if not event or (event['base'],event['alternative']) != (idx,alt):
                    raise ValueError('non-deterministic proposal')
                break
        state = state.play(idx)
    return dict(seed=seed, level=level, side=side, event=event,
                search_ns=search_ns, screen_ns=screen_ns)


class Intervention:
    def __init__(self, v7, event, field):
        self.v7, self.event, self.field = v7, event, field
        self.next = None
        self.applied = False

    def __call__(self, obs):
        if self.applied and self.next is None and obs.target is None:
            self.next = obs.seat
        e = self.event
        if e and len(obs.history) == e['step']:
            if self.applied or teamlead.key(obs) != e['public']:
                raise ValueError('decision applied outside forecast prefix')
            self.applied = True
            return e[self.field]
        return self.v7(obs)


def outcome(pred, players):
    v7, dz = players
    e = pred['event']
    result = {}
    branches = [('base','base'), ('selected','choice')]
    if e and e['choice'] == e['base']:
        branches.append(('shadow','alternative'))
    for name, field in branches:
        actor = Intervention(v7, e, field)
        # Track the next lead for BOTH teams. All agents receive Observation only.
        def opponent(obs):
            if actor.applied and actor.next is None and obs.target is None:
                actor.next = obs.seat
            return dz(obs)

        run.PLAYERS.update(Intervention=actor, DanZero=opponent)
        row = run.game('Intervention-DanZero',pred['seed'],pred['level'],pred['side'])
        if actor.applied != bool(e):
            raise ValueError('unapplied prediction')
        row['next'] = actor.next
        result[name] = row
    return result


def replay_history(root):
    """Put each player's played cards back, then independently replay the public prefix."""
    hands = [list(cards) for cards in root.hands]
    for seat, move in root.history:
        hands[seat].extend(move.cards)
    if any(len(h)!=27 for h in hands) or Counter(c for h in hands for c in h) != Counter(DECK):
        raise ValueError('invalid simulated deck or capacity')
    first = root.history[0][0] if root.history else root.turn
    state = State(tuple(tuple(sorted(h)) for h in hands), first, root.level, root.levels)
    for seat, move in root.history:
        if seat != state.turn:
            raise ValueError('wrong simulated seat')
        state = state.play(state.actions().index(move))
    if state != root:
        raise ValueError('public sequence no longer legal')


def verify_offer(state, event, v7, counts, pilot):
    """Recompute the entire decision on a permutation of the actual hidden hands."""
    alt = dmc.permute(state,Random(39191))
    if state.hands == alt.hands or alt.observe() != state.observe():
        raise ValueError('hidden permutation failed')
    obs = alt.observe()
    repeated = teamlead.compare(obs, v7)
    if event != repeated or len(event['trials']) != teamlead.WORLDS:
        raise ValueError('changed forecast on hidden swap')
    margin = sum(t[1][0]-t[0][0] for t in event['trials'])
    if event['choice'] != event['alternative' if margin>0 else 'base']:
        raise ValueError('decision does not maximize simulated team score')
    counts['swaps'] += 1
    counts['simulations_recomputed'] += 2*teamlead.WORLDS
    if pilot:
        for root in teamlead.worlds(obs):
            replay_history(root)
            counts['world_histories'] += 1


def verify(case, pred, actual, players, counts, pilot):
    seed,level,side = case
    v7,dz = players
    e = pred['event']
    if case != (pred['seed'],pred['level'],pred['side']) or (pred['search_ns']>0)!=bool(e):
        raise ValueError('incorrect prediction schedule or timing')
    branches = {'base':'base','selected':'choice'}
    if e and e['choice'] == e['base']:
        branches['shadow'] = 'alternative'
    if actual.keys() != branches.keys():
        raise ValueError('wrong outcome branches')
    for name,field in branches.items():
        row = actual[name]
        state = deal(seed,level)
        seen = False
        lead = None
        decisions = [0,0]
        if ((row['seed'],row['level'],row['side'])!=case or min(row['policy_ns'])<=0
                or row['pair'] != 'Intervention-DanZero'):
            raise ValueError('outcome schedule or timing mismatch')
        for step,move in enumerate(row['moves']):
            obs = state.observe()
            if seen and lead is None and obs.target is None:
                lead = obs.seat
            ours = obs.seat%2 == side
            decisions[int(not ours)] += 1
            idx = v7(obs) if ours else dz(obs)
            if name == 'base' and not seen and ours and not obs.order and obs.target is None:
                other,_ = continuation.choose(obs,idx)
                if other != idx:
                    if not e or step != e['step'] or other != e['alternative'] or idx != e['base']:
                        raise ValueError('missed first disagreement')
                    verify_offer(state,e,v7,counts,pilot)
                elif e and step == e['step']:
                    raise ValueError('no disagreement at forecast')
            if e and step == e['step']:
                if (not ours or e['seat'] != obs.seat or e['public'] != teamlead.key(obs)
                        or idx != e['base'] or seen):
                    raise ValueError('wrong intervention state')
                seen = True
                idx = e[field]
            if idx != move:
                raise ValueError('policy replay mismatch')
            state = state.play(move)
        if (state.turn is not None or list(state.order) != row['order'] or state.scores[side] != row['net']
                or seen != bool(e) or row['next'] != lead or decisions != row['decisions']):
            raise ValueError('referee or next-lead replay mismatch')
        counts['shadow_games' if name=='shadow' else 'paired_games'] += 1
        counts['shadow_actions' if name=='shadow' else 'paired_actions'] += len(row['moves'])
    if (not e or e['choice'] == e['base']) and actual['base']['moves']!=actual['selected']['moves']:
        raise ValueError('non-intervention did not reproduce V7')
