"""A closed policy language. Snapshots contain numbers, never imported code."""
from copy import deepcopy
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

from . import PP, RULES, pp_policy
from .store import digest, read, seal

NATIVE = RLock()
BUILTINS = ("deep", "specialist", "strict", "pure")
BASE = dict(posterior=None, pilot=0, guard=0., bonus=2., prior=2., mix=.12)
LEGACY_ENGINE = "ca644a1f6f34a10d236d3d6b81e7307a458b355048865b4804b4c28998f16cfb"
LEGACY_POLICY = "97a0914ee2d77f81a633608d9bb4b4cd554118802f691c3ebac21e14889953bc"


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
    # The packager treats every other key as a path relative to projects/pp45.
    result["policy"] = digest({name: sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                               for name in ("policies.py", "pp_policy.py")})
    return result


@lru_cache(maxsize=1)
def engine_id():
    return digest(engine_files())


@lru_cache(maxsize=1)
def legacy_engine_id():
    """Recognize one prior interpreter only with its exact original native inputs."""
    if digest(dict(engine_files(), policy=LEGACY_POLICY)) != LEGACY_ENGINE:
        raise ValueError("legacy engine inputs changed")
    return LEGACY_ENGINE


def validate(spec):
    if not isinstance(spec, dict) or spec.keys() not in (BASE.keys(), BASE.keys() | {"phased"}):
        raise ValueError("unexpected policy fields")
    if "phased" in spec:
        pp_policy.validate(spec["phased"])
        if spec["phased"]["base"] == "deep" and any(spec[k] != v for k, v in BASE.items()):
            raise ValueError("deep base cannot override search")
    coef = spec["posterior"]
    if coef is not None and (not isinstance(coef, list) or len(coef) != 25 or
                             any(type(v) not in (int, float) or not -100 <= v <= 100 for v in coef)):
        raise ValueError("invalid likelihood coefficients")
    if type(spec["pilot"]) is not int or spec["pilot"] not in (0, 64, 128, 192, 288):
        raise ValueError("invalid search budget")
    for k, limit in (("guard", 2), ("bonus", 4), ("prior", 6), ("mix", 1)):
        if type(spec[k]) not in (int, float) or not 0 <= spec[k] <= limit:
            raise ValueError(f"invalid {k}")


def register(home, spec, *, legacy=False):
    validate(spec)
    if legacy and "phased" in spec:
        raise ValueError("legacy policy cannot contain phased weights")
    data = dict(schema=2 if "phased" in spec else 1, rules=RULES,
                engine=legacy_engine_id() if legacy else engine_id(), spec=spec)
    key = digest(data)
    seal(home / "models" / f"{key}.json", data)
    return key


def config(home, version, *, legacy=False):
    if version == "deep":
        return dict(BASE)
    if not isinstance(version, str) or not re.fullmatch("[0-9a-f]{64}", version):
        raise ValueError("invalid version")
    return validate_snapshot(read(home / "models" / f"{version}.json"), version, legacy=legacy)


def validate_snapshot(data, version, *, legacy=False):
    """Validate the same immutable payload whether loaded from a league or a teaching bundle."""
    if (digest(data) != version or not isinstance(data, dict)
            or data.keys() != {"schema", "rules", "engine", "spec"}
            or data["rules"] != RULES or type(data["schema"]) is not int
            or not isinstance(data["spec"], dict)
            or data["schema"] != (2 if "phased" in data["spec"] else 1)):
        raise ValueError("snapshot or engine mismatch")
    if data["engine"] == LEGACY_ENGINE:
        if data["schema"] != 1 or data["engine"] != legacy_engine_id():
            raise ValueError("legacy snapshot or engine mismatch")
    elif legacy or data["engine"] != engine_id():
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


def rollout(view, ids, hands):
    """Caller holds NATIVE. Restore the frozen e11 continuation before every batch."""
    import ctypes as C
    roller = components()[1]
    buf = model()[2]
    if not roller.lib.fast11_init(buf.ctypes.data_as(C.POINTER(C.c_float)), len(buf)):
        raise ArithmeticError("continuation weights")
    return np.asarray(roller.evaluate(view, ids, hands), float)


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
    outcomes = rollout(view, ids, support)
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


def base_action(view, spec):
    """The actual search choice, before any residual. Caller holds NATIVE."""
    if (spec is not None and view.opp_n in (2, 3)
            and spec.get("phased", {}).get("base") != "deep"):
        return late(view, spec)
    return deep.choose(view)


def player(home, version):
    spec = None if version in BUILTINS else config(home, version)
    return make_player(version, spec)


def make_player(version, spec):
    """Build from a verified spec. Only a public View crosses the decision boundary."""
    if version in BUILTINS:
        if spec is not None:
            raise ValueError("builtin policy cannot take a spec")
    else:
        validate(spec)
        spec = deepcopy(spec)
    head = spec.get("phased") if spec is not None else None

    def rerank(view, base):
        with NATIVE:
            return pp_policy.choose(view, base, head, components()[0])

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
            base = base_action(view, spec)
            return rerank(view, base) if head else base
    # Development may reuse deep's public choice, never another policy's residual.
    choose.rerank = rerank if head else None
    return choose
