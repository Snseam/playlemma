"""A closed policy language. Snapshots contain numbers, never imported code."""
from functools import lru_cache
import fcntl
from hashlib import sha256
from pathlib import Path
import re
from threading import RLock

import numpy as np
from compact.nine import finish
from compact.policy import Player
from gpu.sample_fast import sample_hands
from pp45.player import View
from v11.policy import shortlist
from v12 import deep
from v12 import player as v12
from v12.accelerator import Fast
from v13.compact import Specialist
from v13.evidence import evidence, model

from . import PP, RULES
from .store import digest, read, seal

NATIVE = RLock()
BUILTINS = ("deep", "specialist", "strict", "pure")
BASE = dict(posterior=None, pilot=0, guard=0., bonus=2., prior=2., mix=.12)


def prepare():
    """Build sequentially before spawning workers, including the V13 features."""
    cache = PP / "gpu/cache"
    cache.mkdir(exist_ok=True)
    with NATIVE, (cache / "evolution.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        stamp = cache / "evolution.engine"
        if not stamp.exists() or stamp.read_text() != engine_id():
            v12.build()
            stamp.write_text(engine_id())
        model()
        deep.load()
        specialist()


def engine_files():
    folders = ("pp45", "v11", "v12", "v13", "compact", "challenge", "gpu")
    paths = [p for folder in folders for p in (PP / folder).iterdir()
             if p.suffix in (".py", ".cpp", ".hpp", ".h") and p.is_file()]
    paths += [PP / p for p in (
        "compact_data/v8-6.bin", "compact_data/small-5.bin", "v11_data/selected/filter.npz",
        "v11_data/selected/player.json", "v12_data/imit/e7.bin", "v12_data/roller/e11.bin",
        "v12_data/paired-k48/protocol.json", "v12_data/formal-strict/protocol.json",
        "v12_data/formal-pure/protocol.json", "v13_data/weights.json",
        "v13_data/fast/report.json", "v13_data/fast/best.npz")]
    result = {str(p.relative_to(PP)): sha256(p.read_bytes()).hexdigest() for p in paths}
    result["policy"] = sha256(Path(__file__).read_bytes()).hexdigest()
    return result


@lru_cache(maxsize=1)
def engine_id():
    return digest(engine_files())


def validate(spec):
    if not isinstance(spec, dict) or spec.keys() != BASE.keys():
        raise ValueError("unexpected policy fields")
    coef = spec["posterior"]
    if coef is not None and (not isinstance(coef, list) or len(coef) != 25 or
                             any(type(v) not in (int, float) or not -100 <= v <= 100 for v in coef)):
        raise ValueError("invalid likelihood coefficients")
    if type(spec["pilot"]) is not int or spec["pilot"] not in (0, 64, 128, 192, 288):
        raise ValueError("invalid search budget")
    for k, limit in (("guard", 2), ("bonus", 4), ("prior", 6), ("mix", 1)):
        if type(spec[k]) not in (int, float) or not 0 <= spec[k] <= limit:
            raise ValueError(f"invalid {k}")


def register(home, spec):
    validate(spec)
    data = dict(schema=1, rules=RULES, engine=engine_id(), spec=spec)
    key = digest(data)
    seal(home / "models" / f"{key}.json", data)
    return key


def config(home, version):
    if version == "deep":
        return dict(BASE)
    if not isinstance(version, str) or not re.fullmatch("[0-9a-f]{64}", version):
        raise ValueError("invalid version")
    data = read(home / "models" / f"{version}.json")
    if (digest(data) != version or data["schema"] != 1 or data["rules"] != RULES or
            data["engine"] != engine_id()):
        raise ValueError("snapshot or engine mismatch")
    validate(data["spec"])
    return data["spec"]


@lru_cache(maxsize=1)
def specialist():
    return Specialist()


@lru_cache(maxsize=1)
def components():
    cfg = deep.spec()["matches"][0]["first"]
    return Player(PP / cfg["root"]), Fast()


def clear():
    """No decision reuse across timed games or between swapped seats."""
    sample_hands.cache_clear()
    specialist().enemy.cache_clear()
    deep.load().clear_caches()


def _scores(view, ids, hands, spec, priors):
    # Collapse identical rank allocations, retaining their physical multiplicities.
    from collections import Counter
    counts = Counter(hands)
    support = tuple(counts)
    mass = np.asarray(list(counts.values()), float)
    if spec["posterior"] is None:
        from v11.posterior import features
        logits = model()[3].logits(features(view, support)).astype(float) * .88
    else:
        logits = evidence(view, support) @ np.asarray(spec["posterior"])
    w = mass * np.exp(logits - logits.max())
    w = (1 - spec["mix"]) * w / w.sum() + spec["mix"] * mass / mass.sum()
    roller = components()[1]
    buf = model()[2]
    import ctypes as C
    if not roller.lib.fast11_init(buf.ctypes.data_as(C.POINTER(C.c_float)), len(buf)):
        raise ArithmeticError("continuation weights")
    outcomes = np.asarray(roller.evaluate(view, ids, support), float)
    values = outcomes[:, 0] + spec["bonus"] * outcomes[:, 1]
    return {i: float(score + spec["prior"] * priors[i]) for i, score in zip(ids, values @ w)}


def late(view, spec):
    direct = finish(view, True)
    if direct is not None:
        return direct
    q = components()[0].infer(view, (), 0)[0]
    ids = shortlist(view, q, 6, .205, 0)
    if len(ids) == 1:
        return ids[0]
    pilot = spec["pilot"] if len(ids) > 2 else 0
    # At most 576 * len(ids) continuations. Give only the best two the extra work.
    n = 576 if not pilot else pilot + (576 - pilot) * len(ids) // 2
    hands = sample_hands(view.hand, view.opp_n, view.history, view.seat, n)
    if len(hands) < min(16, n):
        return deep.choose(view)
    if pilot and len(hands) > pilot:
        early = _scores(view, ids, hands[:pilot], spec, q)
        ids = sorted(ids, key=lambda i: (early[i], q[i]), reverse=True)[:2]
        hands = hands[pilot:]
    scores = _scores(view, ids, hands, spec, q)
    top, second = sorted(ids, key=lambda i: (scores[i], q[i]), reverse=True)[:2]
    if spec["guard"] and scores[top] - scores[second] < spec["guard"]:
        return deep.choose(view)
    return top


def player(home, version):
    """No access to an opponent id, seed, actual hidden cards or match history."""
    spec = None if version in BUILTINS else config(home, version)

    def choose(view):
        if not isinstance(view, View) or not view.actions:
            raise ValueError("non-terminal PP45 View required")
        if len(view.actions) == 1:
            return 0
        # Several existing C++ kernels have global model pointers.
        with NATIVE:
            if version == "specialist":
                return specialist()(view)
            if version in ("strict", "pure"):
                return v12.choose(view, mode=version)
            if spec is not None and view.opp_n in (2, 3):
                return late(view, spec)
            return deep.choose(view)
    return choose
