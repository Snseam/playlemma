"""Rebuild and audit small public continuation games, without the original private deal."""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

from engines.doudizhu import endplay
from projects.doudizhu.rules import cards, deal
from research.doudizhu.coalition import Game, Public
from research.doudizhu.guarantees import SOURCE

HERE = Path(__file__).resolve().parent
LOG = HERE / "equilibria.jsonl"


def corpus():
    """First five- or six-card public prefix with decisions on both sides, rotation 0 only."""
    with SOURCE.open() as f:
        for row in map(json.loads, f):
            if row["seat"]:
                continue
            state = deal(row["seed"])
            for step, index in enumerate(row["arms"]["v2"]["moves"]):
                if sum(state.actor().counts) in (5, 6):
                    public = Public.observe(state.actor())
                    game = Game(public)
                    if all(game.decisions):
                        yield row["seed"], step, public, game
                        break
                state = state.step(index)


def encode(mixture):
    # Indices are ordered by first occurrence of the View in Game.walk.
    return [[dict(probability=str(p), actions=list(plan)) for plan, p in side.items()]
            for side in mixture]


def decode(record):
    return tuple({tuple(item["actions"]): Fraction(item["probability"]) for item in side}
                 for side in record["strategies"])


def baseline(game):
    """Each decision is evaluated from one local view, shared across hidden deals."""
    pure = tuple({tuple(endplay.choose(v) for v in team): Fraction(1)} for team in game.decisions)
    lo, hi = game.bounds(*pure)
    return {"lower": str(lo), "upper": str(hi), "gap": str(hi - lo)}


def certify(seed, step, public, game, previous=None):
    if previous is None:
        value, strategies, iterations = game.solve()
    else:
        value = Fraction(previous["landlord_value"])
        strategies = decode(previous)
        iterations = previous["iterations"]
    # Verify by unrestricted deviations, even when replaying a stored result.
    if game.bounds(*strategies) != (value, value):
        raise ValueError(f"positive deviation gain at {seed}")
    pool, locked = public.pool()
    result = dict(seed=seed, rotation=0, step=step, landlord=public.landlord, turn=public.turn,
                  counts=list(public.counts), remaining=cards(pool), reserved=cards(locked),
                  worlds=game.worlds, mass=game.mass, decisions=list(map(len, game.decisions)),
                  landlord_value=str(value), strategies=encode(strategies), iterations=iterations,
                  v41=baseline(game))
    if previous is not None and result != previous:
        raise ValueError(f"certificate or V4.1 bounds differ at {seed}")
    return result


def report(rows):
    cases = len(rows)
    gaps = [Fraction(r["v41"]["gap"]) for r in rows]
    return dict(cases=cases, worlds=sum(r["worlds"] for r in rows),
                physical_deals=sum(r["mass"] for r in rows),
                decisions=[sum(r["decisions"][i] for r in rows) for i in range(2)],
                mixed=sum(any(len(m) > 1 for m in r["strategies"]) for r in rows),
                v41_positive_gap=sum(g > 0 for g in gaps), v41_mean_gap=str(sum(gaps) / cases),
                by_remaining=dict(Counter(sum(r["counts"]) for r in rows)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--solve", action="store_true", help="solve again and compare to archive")
    actions.add_argument("--write", action="store_true", help="create a new archive, never overwrite")
    args = parser.parse_args()
    rows = []
    stored = [] if args.write else list(map(json.loads, LOG.read_text().splitlines()))
    for n, (seed, step, public, game) in enumerate(corpus()):
        previous = None if args.write or args.solve else stored[n]
        rows.append(certify(seed, step, public, game, previous))
    encoded = "".join(json.dumps(row, separators=(",", ":"), ensure_ascii=False) + "\n"
                      for row in rows)
    if args.write:
        with LOG.open("x") as stream:
            stream.write(encoded)
    elif encoded != LOG.read_text():
        raise ValueError("different public-game archive")
    print(json.dumps(dict(**report(rows), sha256=sha256(encoded.encode()).hexdigest()), indent=2))


if __name__ == "__main__":
    main()
