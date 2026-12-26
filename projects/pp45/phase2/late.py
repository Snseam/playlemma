"""Information-set best response in short endings against a fixed opponent.

The default opponent is the phase-one style-1 continuation policy. Enumeration
conditions the starting physical-card prior on public legality only. This is a
best response to that continuation and prior, not a Nash equilibrium solver.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations
from math import isfinite
from typing import Callable, Mapping

from pp45.engine import DECK, PASS, Hand, Move, State, legal, remove
from pp45.forecast import _continue
from pp45.player import View

Policy = Callable[[Hand, int, Move | None], Mapping[Move, float]]
Worlds = tuple[tuple[Hand, float], ...]


class _BudgetExceeded(Exception):
    pass


def default_policy(hand: Hand, count: int, target: Move | None):
    """Own cards, opposing count and public target are the only inputs."""
    return {_continue(hand, count, target, 1): 1.0}


def _compatible(view: View, other: Hand) -> bool:
    """Replay public actions with a candidate initial hand, without preferences."""
    mine = tuple(sorted(view.hand + tuple(c for p, m in view.history
                                         if p == view.seat for c in m.cards)))
    theirs = tuple(sorted(other + tuple(c for p, m in view.history
                                       if p != view.seat for c in m.cards)))
    if not Counter(mine + theirs) <= Counter(DECK):
        return False
    if not view.history:
        # A hand-constructed position may specify a public target but no log.
        return not view.target or Counter(mine + theirs + view.target.cards) <= Counter(DECK)
    initial = (mine, theirs) if view.seat == 0 else (theirs, mine)
    s = State(initial, turn=view.history[0][0])
    try:
        for actor, move in view.history:
            if actor != s.turn:
                return False
            s = s.play(move)
    except ValueError:
        return False
    return (s.winner is None and s.turn == view.seat and s.target == view.target
            and s.hands[view.seat] == view.hand
            and s.hands[1-view.seat] == other)


@lru_cache(maxsize=4096)
def enumerate_worlds(view: View, max_worlds: int = 4096) -> Worlds:
    """Exactly enumerate rank hands with physical-subset multiplicities.

    Full game histories leave only n+15 unseen cards. A repeated rank hand has
    weight equal to the number of corresponding physical-card subsets.
    """
    if view.opp_n not in (1, 2, 3) or max_worlds <= 0:
        return ()
    observed = view.hand + tuple(c for _, m in view.history for c in m.cards)
    if not view.history and view.target:
        observed += view.target.cards
    try:
        unseen = remove(DECK, observed)
    except ValueError:
        return ()
    candidates = Counter(combinations(unseen, view.opp_n))
    worlds = tuple((h, weight) for h, weight in candidates.items() if _compatible(view, h))
    return worlds if len(worlds) <= max_worlds else ()


def solve(view: View, *, max_nodes: int = 50000,
          opponent_policy: Policy | None = None,
          worlds: Worlds | None = None, max_worlds: int = 4096) -> dict[Move, float]:
    """Additional expected points per first move, followed by a best response.

    All hidden worlds sharing a public observation use one common next action.
    Opponent actions split those worlds and reweight them by their fixed policy.
    Future own decisions maximize only after combining each observable group.
    Previously banked bomb points are omitted. A positive starting weight may
    be supplied for each world, allowing a behavior-conditioned caller prior.

    Returns an empty dictionary if the public view is outside the short-ending
    domain, no compatible world exists, or the node/world budget is exhausted.
    An invalid supplied policy or distribution raises ValueError.
    """
    if (max_nodes <= 0 or view.opp_n not in (1, 2, 3)
            or not 1 <= len(view.hand) <= (8 if view.opp_n == 1 else 5)):
        return {}
    prior = enumerate_worlds(view, max_worlds) if worlds is None else worlds
    if not prior or len(prior) > max_worlds:
        return {}
    combined = defaultdict(float)
    for cards, weight in prior:
        if (not isfinite(weight) or weight < 0 or len(cards) != view.opp_n
                or cards != tuple(sorted(cards)) or not _compatible(view, cards)):
            raise ValueError("Invalid opponent-world distribution")
        combined[cards] += weight
    prior = tuple(sorted((h, w) for h, w in combined.items() if w > 0))
    weight = sum(w for _, w in prior)
    if not weight:
        raise ValueError("Opponent distribution has zero mass")
    expected_actions = legal(view.hand, view.opp_n, view.target)
    if view.actions != expected_actions:
        raise ValueError("View has an inconsistent legal action list")
    policy = opponent_policy or default_policy
    nodes = 0

    def count():
        nonlocal nodes
        nodes += 1
        if nodes > max_nodes:
            raise _BudgetExceeded

    @lru_cache(maxsize=10000)
    def opponent_actions(hand, count, target):
        available = legal(hand, count, target)
        probabilities = policy(hand, count, target)
        if (not probabilities or any(m not in available or not isfinite(p) or p < 0
                                     for m, p in probabilities.items())):
            raise ValueError("Opponent policy returned illegal probabilities")
        total = sum(probabilities.values())
        if abs(total - 1) > 1e-9:
            raise ValueError("Opponent policy probabilities must sum to one")
        return tuple((m, p) for m, p in probabilities.items() if p)

    @lru_cache(maxsize=None)
    def best(ours, hidden, target):
        count()
        return max(action_total(ours, hidden, target, a)
                   for a in legal(ours, len(hidden[0][0]), target))

    def action_total(ours, hidden, target, action):
        mass = sum(w for _, w in hidden)
        if action == PASS:
            return (-10 * mass if target.kind == "bomb" else 0) + opponent(ours, hidden, None)
        rest = remove(ours, action.cards)
        if not rest:
            bonus = 10 * (action.kind == "bomb")
            return sum((len(h) + bonus) * w for h, w in hidden)
        return opponent(rest, hidden, action)

    @lru_cache(maxsize=None)
    def opponent(ours, hidden, target):
        count()
        groups = defaultdict(lambda: defaultdict(float))
        for cards, w in hidden:
            for action, probability in opponent_actions(cards, len(ours), target):
                after = cards if action == PASS else remove(cards, action.cards)
                groups[action][after] += w * probability
        value = 0.0
        for action, group in groups.items():
            posterior = tuple(sorted(group.items()))
            mass = sum(group.values())
            if action == PASS:
                value += (10 * mass if target.kind == "bomb" else 0) + best(ours, posterior, None)
            elif not posterior[0][0]:
                value -= (len(ours) + 10 * (action.kind == "bomb")) * mass
            else:
                value += best(ours, posterior, action)
        return value

    try:
        return {a: action_total(view.hand, prior, view.target, a) / weight for a in view.actions}
    except _BudgetExceeded:
        return {}


def _corpus(per_group):
    """One previously unseen random-deal position per seed, two sizes balanced."""
    from random import Random
    from pp45.engine import deal

    counts = Counter()
    for seed in range(220001, 240001):
        s = deal(seed)
        rng = Random(seed + 700000)
        while s.winner is None:
            v = View.from_state(s)
            if (2 <= len(v.hand) <= 5 and v.opp_n in (2,3)
                    and counts[v.opp_n] < per_group and len(v.actions) >= 2):
                counts[v.opp_n] += 1
                yield seed, v
                break
            s = s.play(rng.choice(s.actions()))
        if counts[2] == counts[3] == per_group:
            return
    raise RuntimeError("Unable to populate the requested ending corpus")


def benchmark(per_group=128):
    """Loss is evaluated under the exact supplied hard-conditioned prior."""
    from dataclasses import asdict
    from statistics import fmean, median
    from time import perf_counter
    from pp45.forecast import _rollout, estimates
    from pp45.player import label

    rows = []
    for seed, view in _corpus(per_group):
        start = perf_counter()
        worlds = enumerate_worlds(view)
        values = solve(view, worlds=worlds)
        elapsed = perf_counter()-start
        note, baseline = estimates(view)
        row = dict(seed=seed, view=asdict(view), worlds=len(worlds),
                   physical_mass=sum(w for _,w in worlds), seconds=elapsed,
                   solved=bool(values), baseline_note=note)
        if values and baseline:
            best = max(values.values())
            selected = max(view.actions, key=baseline.get)
            greedy = {}
            mass = sum(w for _,w in worlds)
            for action in view.actions:
                if action == PASS:
                    greedy[action] = -(10 if view.target.kind == "bomb" else 0)
                    greedy[action] -= sum(w*_rollout(h,view.hand,None,1)
                                          for h,w in worlds)/mass
                else:
                    rest = remove(view.hand, action.cards)
                    if not rest:
                        greedy[action] = view.opp_n+10*(action.kind=="bomb")
                    else:
                        greedy[action] = -sum(w*_rollout(h,rest,action,1)
                                             for h,w in worlds)/mass
            greedy_selected = max(view.actions, key=greedy.get)
            row.update(best=best, v2_choice=label(selected), v2_loss=best-values[selected],
                       exact_prior_greedy_choice=label(greedy_selected),
                       exact_prior_greedy_loss=best-values[greedy_selected],
                       best_moves=[label(a) for a,x in values.items() if abs(x-best)<1e-9],
                       action_values=[dict(action=label(a), best_response_value=values[a],
                                           v2_hint=baseline[a], exact_prior_greedy_hint=greedy[a])
                                      for a in view.actions])
        rows.append(row)
    summary = {}
    for size in (2,3):
        group = [r for r in rows if r["view"]["opp_n"]==size]
        compared = [r for r in group if "v2_loss" in r]
        losses = [r["v2_loss"] for r in compared]
        controls = [r["exact_prior_greedy_loss"] for r in compared]
        summary[str(size)] = dict(n=len(group), solved=sum(r["solved"] for r in group),
            compared=len(compared), v2_optimal=sum(x<1e-9 for x in losses),
            v2_mean_loss=fmean(losses), v2_max_loss=max(losses),
            exact_prior_greedy_optimal=sum(x<1e-9 for x in controls),
            exact_prior_greedy_mean_loss=fmean(controls),
            median_seconds=median(r["seconds"] for r in group),
            max_seconds=max(r["seconds"] for r in group))
    return dict(spec=dict(seed_start=220001, per_group=per_group,
                         prior="physical subsets conditional on public legality",
                         opponent="phase-one style-1 continuation",
                         objective="optimal information-set response to fixed opponent"),
                summary=summary, rows=rows)


def main():
    import argparse
    import json
    from pathlib import Path
    from pp45.arena import save

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--per-group", type=int, default=128)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--verify", type=Path, help="Recompute a saved benchmark, excluding timings")
    args = ap.parse_args()
    if args.verify:
        if args.output:
            ap.error("--verify and --output cannot be combined")
        previous = json.loads(args.verify.read_text())
        args.per_group = previous["spec"]["per_group"]
    if args.per_group <= 0:
        ap.error("--per-group must be positive")
    result = benchmark(args.per_group)
    if args.verify:
        def without_timing(data):
            out = json.loads(json.dumps(data))
            for row in out["rows"]:
                row.pop("seconds")
            for row in out["summary"].values():
                row.pop("median_seconds")
                row.pop("max_seconds")
            return out
        if without_timing(previous) != without_timing(result):
            raise ValueError("Recomputed ending values differ from archived evidence")
        print("Saved ending evidence verified", flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        save(args.output,result)
    for size, row in result["summary"].items():
        print(size,row,flush=True)


if __name__ == "__main__":
    main()
