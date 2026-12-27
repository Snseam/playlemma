"""Single-knob V7 ablation. Use the V7 decision only to override an opponent pass."""
from dataclasses import dataclass
from research.guandan.initiative import Player
from projects.guandan.game import Observation


def restrict(obs: Observation, base: int, full: int) -> int:
    if (not obs.order and obs.leader is not None and obs.leader % 2 != obs.seat % 2
            and obs.target is not None and base == 0 and full != 0):
        return full
    return base


@dataclass(frozen=True, slots=True)
class Take:
    full: Player

    def __call__(self, obs: Observation) -> int:
        choice, proof = self.full.decide(obs)
        return choice if proof is None else restrict(obs, proof[0], choice)
