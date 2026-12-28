"""Frozen first-party GD108 players. Only the referee constructs observations."""
from dataclasses import replace
from functools import cache, partial
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from threading import Lock

from projects.guandan.game import Observation

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "deploy/gd_inference.json"
LEGACY_IDENTITY = "22616f848ffb4e5e5e0b4d6ab7741f840246daaf35b93aa9e2c083213627c932"
IDENTITY = "37b959da48f20b014e443e7d2698bb6e73661dde6d47b27057bf2da48b60121e"
V8 = "gd-v8-actor-" + LEGACY_IDENTITY[:16]
V9 = "gd-v9-ensemble-" + LEGACY_IDENTITY[:16]
V10 = "gd-v10-team-" + LEGACY_IDENTITY[:16]
V11 = "gd-v11-core-" + IDENTITY[:16]
_LOAD = Lock()
_ACTOR = Lock()


def verify(root=ROOT):
    """The release allowlist also pins the exact networks behind stored schema names."""
    payload = (root / MANIFEST).read_bytes()
    if sha256(payload).hexdigest() != IDENTITY:
        raise ValueError("GD inference manifest changed")
    files = json.loads(payload)
    for name, expected in files.items():
        path = root / name
        if path.resolve() != path or sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"GD inference input changed: {name}")
    return files


@cache
def _player(schema):
    # Build only during local experiments or explicit release preparation. Both
    # production services have read-only code and precompiled, host-local objects.
    try:
        verify()
        if schema == V8:
            from research.guandan.v8.native import Actor

            return Actor(ROOT / "benchmarks/guandan/v8/a1/actor-2000.bin")
        if schema == V9:
            from research.guandan.v9.ensemble import Player
        elif schema == V10:
            from research.guandan.v10.policy import Player
        elif schema == V11:
            from research.guandan.v11.engine import Player
        else:
            raise ValueError("unknown GD inference schema")
        return Player()
    except (OSError, ImportError) as exc:
        raise RuntimeError("GD inference runtime unavailable") from exc


def _view(obs):
    if not isinstance(obs, Observation) or not obs.moves:
        raise ValueError("expected a live GD108 observation")
    # Teaching series start every deal with 27 cards after the exchange.
    # The independent-deal networks cannot use the extra public exchange record.
    if obs.tribute or obs.resisted:
        obs = replace(obs, tribute=(), resisted=False)
    return obs


def _choose(schema, obs):
    obs = _view(obs)
    with _LOAD:
        player = _player(schema)
    if schema == V8:
        # Actor reuses its output buffers. V9 and V10 allocate per call.
        with _ACTOR:
            return player(obs)
    return player(obs)


BASES = {name: partial(_choose, name) for name in (V8, V9, V10, V11)}


# Rounded median first-to-second gap on 13 development deals, one per level.
# V8 logits and V9/V10/V11 team scores have very different units.
GAP = {V8: 7., V9: .22, V10: .24, V11: .30}


def ranked(schema, obs):
    """Up to four close native choices, with the actual frozen choice first."""
    obs = _view(obs)
    if schema not in BASES:
        raise ValueError("unregistered GD native model")
    if len(obs.moves) == 1:
        return ((0, 0.),)
    with _LOAD:
        player = _player(schema)
    if schema == V11:
        best, ids, scores = player.rank(obs)
    elif schema == V10:
        result = player.inspect(obs)
        rows = result["candidates"]
        ids = [r["index"] for r in rows]
        best = ids.index(result["choice"])
        scores = [r["margin"] for r in rows]
    else:
        if schema == V8:
            from research.guandan.v8.native import decode

            # Copy both mutable buffers before another request can reuse them.
            with _ACTOR:
                best = player.rank(obs)
                n = player.count.value
                scores = player.logits[:n]
                buf = player.output[:14 * n]
        else:
            from research.guandan.v9.policy import decode

            best, buf, scores = player.rank(obs)
        ids = None
    if not all(map(isfinite, scores)) or scores[best] != max(scores):
        raise ValueError("inconsistent native ranking")
    chosen = {}
    for i in sorted(range(len(scores)), key=lambda j: (j != best, -scores[j], j)):
        gap = (scores[best] - scores[i]) / GAP[schema]
        if gap > 1.:
            break
        index = ids[i] if ids is not None else obs.moves.index(decode(buf[14*i:14*i+14]))
        chosen.setdefault(index, -gap)
        if len(chosen) == 4:
            break
    return tuple(chosen.items())


def prepare():
    from projects.guandan.game import deal

    obs = deal(176147).observe()
    for pick in BASES.values():
        if pick(obs) not in range(len(obs.moves)):
            raise ValueError("GD native player returned an illegal move")


if __name__ == "__main__":
    prepare()
