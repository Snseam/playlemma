"""Offline PP45 rule binding. Only scoring changes, never the action or belief rules."""
from dataclasses import dataclass, field, InitVar
from functools import lru_cache

from research.pp45.bonus import prepare
from research.pp45.transfer import Adapter, Model
from pp45.player import View


# The plan depends on public state, not bonus. Apply the locked bonus after lookup.
@lru_cache(maxsize=256)
def _routes(view):
    return prepare(view)


@dataclass(frozen=True, eq=False)
class RulePlayer:
    bonus: int
    model: InitVar[Model]
    adapter: Adapter = field(init=False, repr=False, compare=False)
    kind: str = field(init=False)

    def __post_init__(self, model):
        bound = model.bind(self.bonus)
        # The source model may undergo further training. Own a read-only snapshot.
        arrays = [x.copy() for x in (bound.hidden, bound.bias, bound.output)]
        for x in arrays:
            x.flags.writeable = False
        object.__setattr__(self, "adapter", Adapter(*arrays))
        object.__setattr__(self, "kind", model.kind)

    def __call__(self, view: View) -> int:
        if not isinstance(view, View) or not view.actions:
            raise ValueError("Expected a public nonterminal PP45 view")
        if view.opp_n == 1 and len(view.hand) <= 8:
            return _routes(view).evaluate(self.bonus)[0]
        return self.adapter.choose(view)
