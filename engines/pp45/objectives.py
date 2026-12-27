"""Explicit utility with exact single-card endings and estimated full-game search."""
from bisect import bisect_right
from dataclasses import dataclass
from fractions import Fraction
from functools import cache, lru_cache
from hashlib import sha256
from pathlib import Path
from threading import RLock
import ctypes as C
import json

from pp45.belief import sample_hands as exact_hands
from pp45.engine import PASS, legal, remove
from pp45.player import View, label

OBJECTIVES = ("win", "net", "balanced")
BALANCED_BONUS = 3
_LOCK = RLock()


@dataclass(frozen=True)
class ActionValue:
    index: int
    move: object
    net: Fraction | float | None
    win: Fraction | float | None
    utility: Fraction | float | None


@dataclass(frozen=True)
class Report:
    objective: str
    exact: bool
    method: str
    worlds: int
    legal_actions: int
    actions: tuple[ActionValue, ...]
    best_indices: tuple[int, ...]
    choice: int
    note: str

    def as_dict(self):
        """JSON-safe values. Fractions are retained alongside decimal displays."""
        def value(x):
            if x is None:
                return dict(value=None, fraction=None)
            return dict(value=float(x), fraction=str(x) if isinstance(x, Fraction) else None)
        return dict(objective=self.objective, exact=self.exact, method=self.method,
                    worlds=self.worlds, legal_actions=self.legal_actions,
                    best_indices=list(self.best_indices), choice=self.choice, note=self.note,
                    actions=[dict(index=a.index, move=label(a.move), net=value(a.net),
                                  win=value(a.win), utility=value(a.utility)) for a in self.actions])


def _objective(objective):
    if objective not in OBJECTIVES:
        raise ValueError("objective must be win, net or balanced")
    return objective


def _utility(net, win, objective):
    if objective == "win":
        return win
    if objective == "net":
        return net
    return net + BALANCED_BONUS * (2 * win - 1)


def _tie(value, objective):
    return (value.utility, value.win if objective == "net" else value.net, -value.index)


def _report(v, objective, rows, exact, method, worlds, note):
    actions = tuple(ActionValue(i, v.actions[i], net, win, _utility(net, win, objective))
                    for i, net, win in rows)
    best = max(a.utility for a in actions)
    return Report(objective, exact, method, worlds, len(v.actions), actions,
                  tuple(a.index for a in actions if a.utility == best),
                  max(actions, key=lambda a: _tie(a, objective)).index, note)


def _validate(v):
    if not isinstance(v, View) or not v.actions:
        raise ValueError("Expected a nonterminal public View")
    if v.seat not in (0, 1) or v.hand != tuple(sorted(v.hand)):
        raise ValueError("Invalid public View")
    if v.actions != legal(v.hand, v.opp_n, v.target):
        raise ValueError("View.actions must contain every legal action in referee order")


def _one_card(v, objective):
    hands = exact_hands(v.hand, 1, v.history, v.seat)
    if not hands:
        raise ValueError("No physical hand is consistent with the supplied public history")
    ranks = sorted(h[0] for h in hands)
    n = len(ranks)

    def key(pair):
        net, wins = pair
        # All alternatives at a node share the same world count, so the
        # constant -3*n in the balanced utility can be omitted for comparison.
        utility = wins if objective == "win" else net if objective == "net" else net + 6 * wins
        return utility, wins if objective == "net" else net

    @cache
    def best(cards, count):
        # A public pass retains the prefix of physically weighted ranks. Choose
        # one continuation for that information set, never one for each world.
        return max((total(cards, count, a) for a in legal(cards, 1)), key=key)

    def total(cards, count, action):
        if action == PASS:
            return -(len(cards) + (10 if v.target and v.target.kind == "bomb" else 0)) * count, 0
        rest = remove(cards, action.cards)
        bomb = 10 if action.kind == "bomb" else 0
        if not rest:
            return (1 + bomb) * count, count
        stay = bisect_right(ranks, action.rank, 0, count) if action.kind == "single" else count
        after_net, after_wins = best(rest, stay) if stay else (0, 0)
        return bomb * count - len(rest) * (count - stay) + after_net, after_wins

    rows = []
    for i, action in enumerate(v.actions):
        net, wins = total(v.hand, n, action)
        rows.append((i, Fraction(net, n), Fraction(wins, n)))
    return _report(v, objective, rows, True, "exact-one-card", n,
                   "All legal actions; legal-history physical-card prior; objective-optimal continuation. "
                   "Net excludes previously secured bombs. No behavior likelihood or reach-frequency weighting.")


@lru_cache(maxsize=1)
def _models():
    from compact.policy import Player
    from v12.deep import spec
    from v12.accelerator import Fast
    from v11.filter import Posterior
    root = Path(__file__).resolve().parents[2] / "projects" / "pp45"
    cfg = spec()["matches"][0]["first"]
    # The archival builder writes to one shared filename. Compile once before
    # starting workers so no process overwrites another's loaded library.
    if not (root / "compact/cache/player.so").is_file():
        raise RuntimeError("Run make build at the repository root before sampling")
    path = root / cfg["root"]
    if sha256(path.read_bytes()).hexdigest() != cfg["sha256"]:
        raise ValueError("V12 root weights differ from the frozen protocol")
    model = Player(path)
    previous = Player(root / "compact_data/v8-6.bin")
    roller = Fast()
    data = (root / cfg["roller"]).read_bytes()
    if sha256(data).hexdigest() != cfg["roller_sha"]:
        raise ValueError("V12 continuation weights differ from the frozen protocol")
    params = (C.c_float * (len(data)//4)).from_buffer_copy(data)
    old = json.loads((root / "v11_data/selected/player.json").read_bytes())
    post = Posterior(root / old["filter"], old["filter_sha"])
    return cfg, model, previous, roller, params, post


def _estimated(v, objective, include):
    from gpu.sample_fast import sample_hands
    cfg, model, previous, roller, params, post = _models()
    blend = cfg.get("blend", 1.) if v.opp_n <= cfg.get("threshold", 14) else cfg.get("opening_blend", 0.)
    q = list(model.infer(v, (), 0)[0])
    if blend != 1:
        old = previous.infer(v, (), 0)[0]
        q = [b + blend*(a-b) for a, b in zip(q, old)]
    phase = "open" if not v.history else "late" if v.opp_n <= 6 else "follow" if v.target else "renew"
    settings = cfg.get("alt", {}).get(phase, {})
    # Eight proposals retain more alternatives than deep's six. Always include
    # finishing moves and bombs so neither objective bypasses their evaluation.
    selected = set(sorted(range(len(q)), key=lambda i: (-q[i], i))[:8])
    selected.update(i for i, a in enumerate(v.actions) if a.cards == v.hand or a.kind == "bomb")
    if include is not None:
        selected.add(include)
    ids = sorted(selected)
    hands = sample_hands(v.hand, v.opp_n, v.history, v.seat, settings.get("n", 576))
    if not hands:
        choice = max(range(len(q)), key=lambda i: (q[i], -i))
        return Report(objective, False, "network-fallback", 0, len(v.actions),
                      tuple(ActionValue(i, a, None, None, None) for i, a in enumerate(v.actions)),
                      (), choice, "No compatible samples found. V12 root proposal used without utility estimation; "
                      "no objective optimum is claimed. Check the completeness and consistency of public history.")
    weights = [1.] * len(hands)
    power = settings.get("power", 0.)
    if power and v.history and 1 < v.opp_n < 15:
        weights = post.weights(v, hands, power, .12)
    # Native V12 inference stores global weights. Reset them immediately before
    # evaluation while serializing this API's calls.
    if not roller.lib.fast11_init(params, len(params)):
        raise ValueError("V12 continuation initialization failed")
    raw = roller.evaluate(v, ids, hands)
    mass = sum(weights)
    rows = []
    for i, (points, signs) in zip(ids, raw):
        net = sum(w*x for w, x in zip(weights, points)) / mass
        win = sum(w*(s+1)/2 for w, s in zip(weights, signs)) / mass
        rows.append((i, net, win))
    coverage = ("Top eight V12 proposals plus all finishing moves and bombs" +
                (" and the requested action" if include is not None else ""))
    return _report(v, objective, rows, False, "v12-common-world-rollout", len(hands),
                   coverage + "; shared sampled worlds; "
                   "V12 continuation weights and behavior posterior. Utility uses the declared objective, "
                   "with no network score added. The continuation policy remains frozen and is not globally optimal. "
                   "Candidate coverage, timing parity and full-game strength are unverified.")


def solve(view, objective="net", *, include=None):
    """Evaluate a public View and return a Report with all objective ties.

    Against one card with at most eight cards in hand, enumerate every legal
    action exactly under the legal-history physical prior. Else estimate a
    candidate set with frozen V12 root/continuation models. Win is P(first out),
    net is expected unsettled score, balanced is net + 3*(2*win - 1).
    Include a student's action in the same sample as the usual proposals.
    """
    _objective(objective)
    _validate(view)
    if include is not None and (type(include) is not int or not 0 <= include < len(view.actions)):
        raise ValueError("Expected a legal action index")
    with _LOCK:
        if view.opp_n == 1 and len(view.hand) <= 8:
            return _one_card(view, objective)
        if len(view.actions) == 1:
            return Report(objective, False, "forced", 0, 1,
                          (ActionValue(0, view.actions[0], None, None, None),), (0,), 0,
                          "Only one legal action. No value estimate was computed.")
        return _estimated(view, objective, include)


class _Player:
    def __init__(self, objective):
        self.objective = _objective(objective)
        self.last_report = None

    def analyze(self, view):
        self.last_report = solve(view, self.objective)
        return self.last_report

    def __call__(self, view):
        return self.analyze(view).choice


def make_player(objective="net"):
    """Create a sequential, public-view-only player for one explicit objective."""
    return _Player(objective)
