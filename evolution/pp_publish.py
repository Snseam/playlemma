"""Mirror a verified PP45 release to a data-only teaching snapshot."""
import os
from pathlib import Path
import re

from . import RULES, policies, publication, store


def validate_champion(payload):
    if (not isinstance(payload, dict) or payload.keys() != {"rules", "version", "model"}
            or payload["rules"] != RULES or not isinstance(payload["version"], str)
            or not isinstance(payload["model"], dict)):
        raise ValueError("invalid PP45 publication")
    version, model = payload["version"], payload["model"]
    if version in ("deep", "specialist"):
        if model != {"builtin": version}:
            raise ValueError("wrong built-in player")
    else:
        policies.validate_snapshot(model, version)
    return payload


def snapshot(home, version):
    if version in ("deep", "specialist"):
        model = {"builtin": version}
    elif isinstance(version, str) and re.fullmatch("[a-f0-9]{64}", version):
        model = store.read(home / "models" / f"{version}.json")
    else:
        raise ValueError("unknown champion")
    return validate_champion(dict(rules=RULES, version=version, model=model))


def choose(view, model):
    if "builtin" in model:
        version, spec = model["builtin"], None
    else:
        version, spec = store.digest(model), model["spec"]
    return int(policies.make_player(version, spec)(view))


def publish(home, path=None):
    """Serialize competing publishers with releases. Never copy an experimental split."""
    from . import runtime
    path = path or os.environ.get("PLAYLEMMA_PP_CHAMPION")
    if not path:
        return
    with runtime._transaction(home, mirror=False) as db:
        version = runtime._current(db)["champion"]
        publication.publish(Path(path), snapshot(home, version))
    return version
