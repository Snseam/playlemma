"""Independent offline check of V14's two- and three-card PP45 support."""

from collections import Counter
from itertools import combinations_with_replacement
from math import comb, isfinite, prod

from pp45.engine import DECK, PASS, State, legal, remove
from pp45.player import View


def _checkpoints(view, revealed):
    """Record future plays before each pass or single against one card."""
    ours, target = 15, None
    for seat, move in view.history:
        if seat == view.seat:
            ours -= len(move.cards)
        else:
            if move == PASS or (ours == 1 and move.kind == "single"):
                yield revealed, ours, target, move
            revealed = remove(revealed, move.cards)
        target = None if move == PASS else move


def _replay(view, known, hand):
    # Every candidate contains all the same future plays and has the same size.
    # Except at the checkpoints, legality depends only on those plays, the
    # target and hand sizes. One complete referee replay checks that common part.
    initial = list(known)
    other = 1 - view.seat
    initial[other] = tuple(sorted(initial[other] + hand))
    state = State(tuple(initial), turn=view.history[0][0])
    for seat, move in view.history:
        if seat != state.turn:
            raise ValueError("wrong turn in PP45 history")
        state = state.play(move)
    if View.from_state(state) != view:
        raise ValueError("history does not reproduce the PP45 view")


def _support(view):
    known = [view.hand, ()] if view.seat == 0 else [(), view.hand]
    for seat, move in view.history:
        if type(seat) is not int or seat not in (0, 1):
            raise ValueError("invalid PP45 seat")
        known[seat] += move.cards
    other = 1 - view.seat
    if len(known[view.seat]) != 15 or len(known[other]) + view.opp_n != 15:
        raise ValueError("expected a full PP45 deal")

    known = [tuple(sorted(cards)) for cards in known]
    stock = Counter(remove(DECK, known[0] + known[1]))
    checks = tuple(_checkpoints(view, known[other]))
    replayed = False
    for hand in combinations_with_replacement(sorted(stock), view.opp_n):
        copies = prod(comb(stock[rank], n) for rank, n in Counter(hand).items())
        if not copies:
            continue
        if any(
            move not in legal(tuple(sorted(revealed + hand)), ours, target)
            for revealed, ours, target, move in checks
        ):
            continue
        if not replayed:
            _replay(view, known, hand)
            replayed = True
        yield hand, copies
    if not replayed:
        raise ValueError("no opponent hand is consistent with PP45 history")


def verify_exact(view: View, hands, counts) -> None:
    """Require ordered rank tuples and a matching vector of physical multiplicities."""
    if (
        not isinstance(view, View)
        or type(view.seat) is not int
        or view.seat not in (0, 1)
        or type(view.opp_n) is not int
        or view.opp_n not in (2, 3)
    ):
        raise ValueError("expected a PP45 view with two or three opponent cards")
    if not isinstance(hands, tuple) or any(
        not isinstance(hand, tuple)
        or len(hand) != view.opp_n
        or any(type(rank) is not int for rank in hand)
        for hand in hands
    ):
        raise ValueError("expected tuples of integer ranks")
    # Read NumPy's native float64 buffer without importing NumPy or casting values.
    try:
        values = memoryview(counts)
    except TypeError as exc:
        raise ValueError("expected a float64 counts vector") from exc
    if values.format != "d" or values.shape != (len(hands),):
        raise ValueError("wrong counts dtype or shape")

    rows = zip(_support(view), hands, values, strict=True)
    for index, ((hand, copies), actual, count) in enumerate(rows):
        if actual != hand:
            raise ValueError(f"wrong PP45 support or order at row {index}")
        if not isfinite(count) or count != copies:
            raise ValueError(f"wrong physical multiplicity at row {index}")
