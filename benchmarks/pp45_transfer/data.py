"""Independent PP45 deals, scripted reachable endings and counterfactual training."""
from hashlib import sha256
from random import Random

import numpy as np

from research.pp45.bonus import prepare
from research.pp45.transfer import baseline, candidates, check_bonus, features
from pp45.engine import DECK, PASS, State, deal, remove
from pp45.player import View

# Special-case hands have disjoint ranks-as-multisets across the three splits.
# Each normal deal and all its counterfactuals stay in the same split.
PLAN = {
    "train": dict(first=928100001, deals=32768, endings=1000, bonuses=[0, 3, 7, 10]),
    "dev": dict(first=928200001, deals=2048, endings=160, bonuses=[4, 8]),
    "test": dict(first=928300001, deals=16384, endings=400, bonuses=[1, 2, 6, 9]),
}


def split_of(hand):
    bucket = sha256(bytes(hand)).digest()[0] % 10
    return "train" if bucket < 6 else "dev" if bucket < 8 else "test"


def endings(split):
    """One legal plane and three rising bombs leave a seven-card decision."""
    rng = Random(PLAN[split]["first"] + 4000000)
    seen = set()
    for _ in range(100000):
        a, b, c, quad = rng.sample(range(3, 13), 4)
        a, b, c = sorted((a, b, c))
        starts = [r for r in range(3, 13) if {r, r + 1}.isdisjoint((a, b, c, quad))]
        if not starts:
            continue
        low = rng.choice(starts)
        core = (low, low + 1) * 3
        pool = list(remove(DECK, (a, b, c, quad) * 4 + core))
        rng.shuffle(pool)
        hand = tuple(sorted((quad,) * 4 + tuple(pool[:3])))
        if hand in seen or split_of(hand) != split:
            continue
        wings = tuple(r for r in pool[3:] if r not in core)[:4]
        if len(wings) != 4:
            continue
        plane = tuple(sorted(core + wings))
        ours = tuple(sorted(hand + (a, c) * 4))
        exposed = plane + (b,) * 4
        last = rng.choice(remove(DECK, ours + exposed))
        state = State((ours, tuple(sorted(exposed + (last,)))), turn=1)
        for kind, cards in (("plane", plane), ("bomb", (a,) * 4), ("bomb", (b,) * 4),
                            ("bomb", (c,) * 4), ("pass", PASS.cards)):
            move = next(m for m in state.actions() if m.kind == kind and m.cards == cards)
            state = state.play(move)
        view = View.from_state(state)
        if view.hand != hand or view.opp_n != 1 or view.target is not None:
            raise ValueError("Invalid ending construction")
        seen.add(hand)
        yield view
        if len(seen) == PLAN[split]["endings"]:
            return
    raise ValueError("Not enough unique hands")


def scores(state, bonus):
    """Terminal net by seat. The PP45 referee already tracks only effective bombs."""
    check_bonus(bonus)
    delta = (bonus - 10) * (state.bombs[0] - state.bombs[1])
    return state.scores[0] + delta, state.scores[1] - delta


def finish(state):
    while state.winner is None:
        view = View.from_state(state)
        state = state.play(view.actions[baseline(view)])
    return state


def training_positions():
    """Only the offline scorer may use hidden hands. E7 controls both continuations."""
    spec = PLAN["train"]
    for seed in range(spec["first"], spec["first"] + spec["deals"]):
        state = deal(seed)
        if not any(h.count(r) == 4 for h in state.hands for r in h):
            continue  # These trajectories cannot yield a bomb decision.
        while state.winner is None:
            view = View.from_state(state)
            ids = candidates(view)
            if len(ids) > 1 and not (view.opp_n == 1 and len(view.hand) == 7
                                     and split_of(view.hand) != "train"):
                finals = [finish(state.play(view.actions[i])) for i in ids]
                yield features(view, ids), [[scores(s, b)[view.seat] for s in finals]
                                            for b in spec["bonuses"]], seed
            state = state.play(view.actions[ids[0]])


def training_data():
    blocks, seeds = [], set()
    bonuses = PLAN["train"]["bonuses"]

    def add(x, values):
        # Targets are gains over E7's move on the identical initial deal.
        for b, row in zip(bonuses, values, strict=True):
            for vec, gain in zip(x, row[1:], strict=True):
                blocks.append([*vec, (b - 10) / 10, float(gain - row[0]) / 10])

    for x, values, seed in training_positions():
        add(x, values)
        seeds.add(seed)
    normal = len(blocks)
    for view in endings("train"):
        table = prepare(view)
        ids = candidates(view)
        add(features(view, ids), [[values[i] for i in ids]
                                 for _, values in map(table.evaluate, bonuses)])
    rows = np.asarray(blocks, dtype="<f8")
    meta = dict(natural_deals=len(seeds), natural_rows=normal, ending_rows=len(rows) - normal,
                sha256=sha256(rows.tobytes()).hexdigest())
    return rows[:, :-2], rows[:, -2], rows[:, -1], meta
