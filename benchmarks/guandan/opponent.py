"""An independent hand-coded opponent with no engine imports."""
from projects.guandan.cards import BOMBS, PASS
from projects.guandan.game import Observation


def reserve(obs: Observation) -> int:
    """Keep a long bomb in reserve, play long runs early, overtake rarely."""
    if len(obs.moves) == 1:
        return 0
    ranking = []
    near = min((n for seat, n in enumerate(obs.counts)
                if n and seat % 2 != obs.seat % 2), default=27) <= 4
    for i, move in enumerate(obs.moves):
        if len(move.cards) == len(obs.hand):
            return i
        if move == PASS:
            if obs.leader == obs.seat ^ 2:
                # Keep looking for a possible instant finish.
                ranking.append((0, 0, 0, i))
            else:
                ranking.append((3, 0, 0, i))
        elif move.kind in BOMBS:
            priority = 2 if near or len(obs.hand) <= 8 else 4
            ranking.append((priority, *move.strength(obs.level), i))
        else:
            run = move.kind in ("straight", "pairs", "triples")
            ranking.append((1 if run else 2, -len(move.cards), move.strength(obs.level)[1], i))
    return min(ranking)[-1]
