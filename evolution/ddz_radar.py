"""DDZ metadata sources and the finite menu of local policy experiments."""

from collections import Counter
import re

RULES = "DDZ54-call-v1"
PAPERS = 'ti:"DouDizhu" OR ti:"Dou Dizhu" OR ti:"斗地主" OR abs:"DouZero" OR abs:"DouDizhu"'
SEARCH = "doudizhu OR douzero OR 斗地主 in:name,description archived:false fork:false"
TOPIC = r"斗地主|dou[ -]?di[ -]?zhu|douzero|hyperdou"
_REPOS = {"douzero": "kwai/DouZero", "vrpo": "AtaraxosAI/doudizhu"}
PROJECTS = {f"github.{kind}.{key}": repo for key, repo in _REPOS.items()
            for kind in ("commits", "tags", "releases")}
SEEDS = (
    ("DouZero: Mastering DouDizhu with Self-Play Deep Reinforcement Learning",
     "https://arxiv.org/abs/2106.06135", "v1", "unknown",
     "分角色比较合法动作价值，以终局收益训练。需要另行核对叫分规则。", ("value", "partner")),
    ("GAE Falls Short in Imperfect-Information Self-Play Reinforcement Learning",
     "https://arxiv.org/abs/2605.19235", "v2", "unknown",
     "作者用期望回报减少动作采样噪声。这里仅检验本地配对续打后的保守改选。", ("guard",)),
    ("VRPO · DouDizhu", "https://github.com/" + _REPOS["vrpo"],
     "acdcf199cf422e2b683cb22142b8e7cb33b14460", "MIT",
     "集中式评价不可供实战选手调用。仅尝试利用可见信息校准本地动作分。", ("value",)),
)
_TRIALS = {
    "value": (r"douzero|value|monte carlo|动作价值|叫分", "校正原生网络动作分与叫分强度。"),
    "structure": (r"partition|structure|拆牌|余牌|牌型", "检查拆牌、余牌组合和保留炸弹的效果。"),
    "partner": (r"farmer|teammate|partner|cooperat|农民|让牌|配合", "只按公开牌史和余牌数校准农民配合。"),
    "guard": (r"guard|variance|constraint|回退|方差|防守", "限制低置信改选，检验报单与紧急拦截。"),
    "none": ("", "仅归档，不生成候选。"),
}


def match(text):
    if not re.search(TOPIC, text):
        return []
    return [k for k, (pattern, _) in _TRIALS.items() if pattern and re.search(pattern, text)]


def hypothesis(record, knob, text):
    return dict(game="doudizhu", rules=RULES, mechanism=_TRIALS[knob][1],
                rule_gap="三人递增叫分，叫分前不可见底牌。保留流局、炸弹和春天，按本地合法表选牌。",
                controls=["冻结父版", "同牌三座轮换", "区分地主和农民，保留原始净分"],
                falsifier="独立验收未通过，或单批原始净分降低", budget="只在本地拟合有限系数，不加载外来权重。",
                stop="越权、非法、超预算或复算不一致均禁止晋级。")


def summary(result):
    counts = Counter(c["knob"] for c in result["cards"] if c["eligible"])
    return dict(game="doudizhu", rules=RULES, added=result["added"], total=result["total"],
                cards=len(result["cards"]), eligible=result["eligible"], errors=len(result["errors"]),
                knobs={k: counts[k] for k in _TRIALS if k != "none"})
