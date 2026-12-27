"""Optional final-duel correction for a deterministic or randomized base player.

Keep the proposal unless replacing it guarantees the highest remaining score.
Scope is a single GD108 deal, not a series with future tribute or hidden objectives.
"""
from dataclasses import dataclass
from typing import Callable

from engines.guandan.endgame import solve
from projects.guandan.game import Observation

MAX_CARDS = 8


def applicable(obs: Observation) -> bool:
    return (len(obs.order) == 2 and obs.order[0] % 2 != obs.order[1] % 2
            and sum(obs.counts) <= MAX_CARDS and len(obs.moves) > 1)


def correct(obs: Observation, proposal: int) -> int:
    if type(proposal) is not int or not 0 <= proposal < len(obs.moves):
        raise ValueError("illegal proposal")
    if not applicable(obs):
        return proposal
    # Once inside the 8-card duel, every descendant remains in the same
    # finite subgame. Never abandon a forcing line due to a later node cap.
    cert = solve(obs, max_cards=MAX_CARDS, max_nodes=float("inf"))
    ceiling = 2 if obs.order[0] % 2 == obs.seat % 2 else -1
    if cert is None or max(cert.values) < ceiling or proposal in cert.best:
        return proposal
    return cert.best[0]


@dataclass(frozen=True)
class Guard:
    base: Callable[[Observation], int]

    def __call__(self, obs):
        return correct(obs, self.base(obs))
