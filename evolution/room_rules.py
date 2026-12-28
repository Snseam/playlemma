"""Closed, versioned 15/16-card practice contracts. No uploaded code."""
from functools import lru_cache
from hashlib import sha256
from inspect import getsource
from pathlib import Path
import sys

from . import PP, room_cards as cards
from .arena import CLOCKS, Problem, check
from .store import digest

LENGTHS = (8, 10)
FORMAT = dict(first_leader="uniform", next_leader="previous_finisher", seats="fixed",
              settle="sum_net", tie="draw")
PRIVATE = dict(public=False, replay_share=False, research=False, training=False,
               teaching=False, experimental=False)
BUDGETS = {f"pp.{speed}@1": speed for speed in CLOCKS}
PROPOSALS = {"format": "局数与先手", "rules": "牌型与压牌", "scoring": "计分",
             "dealer": "发牌", "objective": "整房胜负"}


@lru_cache(maxsize=2)
def example(variant):
    # A fixed excerpt from the server's own settlement and transition functions.
    return (f"CARDS = {variant.size}\nBOMB = {variant.scoring['effective_bomb_points']}\n\n"
            + getsource(cards.score_parts) + "\n" + getsource(cards.next_leader)
            + "\nassert sum(score_parts([0, CARDS], [0, 0], CARDS, BOMB)) == 2 * CARDS\n"
            + "assert sum(score_parts([0, 7], [0, 1], CARDS, BOMB)) == -3\n"
            + "assert next_leader(0, 1, 8) == 0\n")


def catalog(variant=cards.PP45):
    return dict(game=variant.game, template=variant.template, rules=variant.rules, dealer=variant.dealer,
                cards_per_seat=variant.size, deck_codes=sorted(variant.codes),
                aaa_bomb=variant == cards.PP48, last_four_two=variant == cards.PP45,
                python_example=example(variant), changes=variant.scoring,
                format=FORMAT.copy(), hands=list(LENGTHS), objective="room_net",
                budgets={key: dict(step_seconds=CLOCKS[s][0], seat_seconds_per_hand=CLOCKS[s][1])
                         for key, s in BUDGETS.items()},
                proposal_categories=PROPOSALS.copy(),
                allowed_modes=["practice"], consent=PRIVATE.copy(), version=variant.policy,
                strength="baseline_unrated")


def invalid(path, message, code="UNSUPPORTED"):
    raise Problem(422, message, issues=[dict(path=path, code=code, message=message)],
                  proposal_path="/arena/v2/proposals")


def fields(value, allowed, path=""):
    if not isinstance(value, dict):
        invalid(path, "需要 JSON 对象", "INVALID_FIELD")
    for key in value:
        if key not in allowed:
            invalid(f"{path}/{key}", "未知房规字段", "INVALID_FIELD")


def exact(value, expected, path):
    if type(value) is not type(expected) or value != expected:
        invalid(path, f"当前只支持 {expected!s}")


def variant_of(data):
    name = data.get("template")
    if not isinstance(name, str) or name not in cards.BY_TEMPLATE:
        invalid("/template", "请选择已登记的规则模板")
    return cards.BY_TEMPLATE[name]


def proposal(data, version):
    """Private feedback for manual review. Never interpreted as a room request."""
    fields(data, {"client_version", "template", "category", "description"})
    check(data.get("client_version") == version, "注册版本不一致", 409, reason="VERSION_MISMATCH")
    variant_of(data)
    category = data.get("category")
    if not isinstance(category, str) or category not in PROPOSALS:
        invalid("/category", "请选择房规类别", "INVALID_FIELD")
    description = data.get("description")
    if not isinstance(description, str) or not description.isprintable() or not 1 <= len(description.strip()) <= 240:
        invalid("/description", "请用一行文字说明条款，最多 240 字", "INVALID_FIELD")
    return dict(data, description=description.strip())


def expand(data, key, defaults, required=()):
    value = data.get(key, {})
    fields(value, defaults, "/" + key)
    for name, expected in defaults.items():
        if name in required or name in value:
            exact(value.get(name), expected, f"/{key}/{name}")
    return defaults.copy()


def normalize(data, version):
    """Only explicitly supported combinations compile. Client identity is authenticated."""
    fields(data, {"schema", "game", "template", "client_version", "changes", "dealer", "format",
                  "objective", "budget", "mode", "opponent", "consent"})
    check(data.get("client_version") == version, "注册版本不一致", 409, reason="VERSION_MISMATCH")
    variant = variant_of(data)
    required = dict(schema="room-request/1", game=variant.game, template=variant.template,
                    dealer=variant.dealer, objective="room_net")
    for name, value in required.items():
        exact(data.get(name), value, "/" + name)
    fmt = data.get("format")
    fields(fmt, {*FORMAT, "hands"}, "/format")
    hands = fmt.get("hands")
    if type(hands) is not int or hands not in LENGTHS:
        invalid("/format/hands", "每房局数须选择 8 或 10", "INVALID_FIELD")
    fmt = expand(data, "format", dict(FORMAT, hands=hands))
    scoring = expand(data, "changes", variant.scoring)
    consent = expand(data, "consent", PRIVATE)
    budget = data.get("budget")
    if not isinstance(budget, str) or budget not in BUDGETS:
        invalid("/budget", "请选择已登记时限")
    mode = data.get("mode")
    if mode not in ("practice", "challenge"):
        invalid("/mode", "请选择私密练习或主力挑战")
    selection = "compatible_baseline" if mode == "practice" else "champion"
    opponent = expand(data, "opponent", {"selection": selection}, required=("selection",))
    return dict(required, client_version=version, changes=scoring, format=fmt, consent=consent,
                budget=budget, mode=mode, opponent=opponent)


def engine_id():
    from .policies import engine_id as identity
    return identity()


@lru_cache(maxsize=1)
def lightweight_id():
    # The independent public-view policy needs no 15-card native weights.
    paths = [PP / "pp45" / name for name in ("engine.py", "player.py")]
    paths.append(Path(__file__).with_name("room_policy.py"))
    return digest({p.name: sha256(p.read_bytes()).hexdigest() for p in paths})


@lru_cache(maxsize=2)
def runtime_identity(engine):
    # Code and native weights are fixed for the lifetime of the serving process.
    return digest(["runtime", engine, sys.version, {
        name: sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        for name in ("arena.py", "rooms.py", "room_rules.py", "room_cards.py")
    }])


def binding(spec):
    """Names are for display. Execution and recovery require the exact same inputs."""
    variant = variant_of(spec)
    speed = BUDGETS[spec["budget"]]
    rules_id = digest(["rules", variant.rules, spec["changes"]])
    dealer_id = digest(["dealer", spec["dealer"]])
    format_id = digest(["format", spec["format"], "terminate-on-penalty@1"])
    track_id = digest(["track", rules_id, dealer_id, format_id, spec["objective"],
                       "absolute-seat@1", spec["budget"], CLOCKS[speed]])
    try:
        engine = engine_id() if variant == cards.PP45 else lightweight_id()
        runtime_id = runtime_identity(engine)
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        raise Problem(503, "基础陪练不可用", reason="PACKAGE_UNAVAILABLE") from exc
    policy_id = digest(["policy", engine, variant.policy])
    return dict(rules_id=rules_id, dealer_id=dealer_id, format_id=format_id,
                track_id=track_id, runtime_id=runtime_id, policy_id=policy_id,
                binding_id=digest(["binding", track_id, runtime_id, policy_id]))


def offer(spec, owner, offer_id, expires):
    ids = binding(spec)
    speed = BUDGETS[spec["budget"]]
    variant = variant_of(spec)
    contract = dict(request=spec, **ids, rules=variant.rules, version=variant.policy,
                    cards_per_seat=variant.size,
                    step_seconds=CLOCKS[speed][0], seat_seconds_per_hand=CLOCKS[speed][1],
                    units=spec["format"]["hands"], strength="baseline_unrated",
                    penalty="terminate_without_room_net", expires=expires, offer_id=offer_id)
    return dict(**contract, contract_hash=digest(["contract/1", owner, contract]))


def validate(contract, owner):
    """Reject stale offers and fail closed after an incompatible server restart."""
    spec = normalize(contract["request"], contract["request"]["client_version"])
    expected = offer(spec, owner, contract["offer_id"], contract["expires"])
    check(spec["mode"] == "practice" and digest(expected) == digest(contract),
          "房规或策略版本已变，请重新预检", 409, reason="STALE_OFFER")
