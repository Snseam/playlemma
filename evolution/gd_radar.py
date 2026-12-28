"""GD108-v1 literature, fixed feeds and local hypotheses. No asset or engine imports."""

import re
from collections import Counter


RULES = "GD108-v1"
_TARGET = ("GD108-v1 双副 108 张，四人各 27 张、对家组队。只见本座手牌和公开信息。"
           "独立单副无贡牌，按头游和搭档名次计队伍净级分 ±1/2/3，不推断过 A 胜率。")

# Only these constant paths can be polled. Never follow URLs from the feeds or inbox.
_REPOS = {
    "danzero": "submit-paper/Danzero_plus",
    "danlm": "dashidhy/DanLM",
    "cardks": "Calix-L/CardKS",
    "danks": "Calix-L/DanKS",
    "openguandan": "GameAI-NJUPT/OpenGuanDan",
}
PROJECTS = {f"github.{kind}.{key}": name for key, name in _REPOS.items()
            for kind in ("commits", "tags", "releases")}
PAPERS = ('ti:"GuanDan" OR ti:"Guan Dan" OR ti:"掼蛋" OR abs:"GuanDan" OR ti:"DanZero" '
          'OR ti:"DanLM" OR ti:"CardKS" OR ti:"DanKS" OR ti:"OpenGuanDan" OR ti:"GuanZero"')
SEARCH = "掼蛋 OR guandan OR danzero OR danlm OR cardks OR danks in:name,description archived:false fork:false"
TOPIC = r"掼蛋|guan[ -]?dan|danzero|danlm|cardks|\bdanks\b|guanzero"

# Revisions checked against the local literature index and cached Atom / repository trees.
# A LICENSE path alone is insufficient evidence for an SPDX identifier.
_DANLM_LICENSE = "Apache-2.0 + Section 10 (non-commercial)"
SEEDS = (
    ("DanZero: Mastering GuanDan Game with Reinforcement Learning",
     "https://arxiv.org/abs/2210.17087", "v1", "unknown",
     "作者用自博弈的终局回报学习深度蒙特卡洛动作价值。", ("value",)),
    ("DanZero+: Dominating the GuanDan Game through Reinforcement Learning",
     "https://arxiv.org/abs/2312.02561", "v1", "unknown",
     "作者用预训练模型缩小策略学习面对的动作空间。", ("search",)),
    ("CardKS: Residual Key-Structure Modeling for Long-Horizon Decisions",
     "https://arxiv.org/abs/2612.18124", "v1", "unknown",
     "作者按出牌后可组成的互不重叠牌组筛选候选，再学习条件策略。", ("structure",)),
    ("OpenGuanDan: A Large-Scale Imperfect Information Game Benchmark",
     "https://arxiv.org/abs/2602.00676", "v1", "unknown",
     "作者提供逐座独立接口，在多副赛中比较不同对手和搭档。", ("partner",)),
    ("Evaluating and Enhancing LLMs Agent based on Theory of Mind in Guandan",
     "https://arxiv.org/abs/2408.02559", "v1", "unknown",
     "作者用规则、当前状态与历史推测队友和对手的行动。", ("posterior",)),
    ("The Predictive–Optimization Gap in GuanDan Self-Play",
     "https://arxiv.org/abs/2610.29411", "v1", "unknown",
     "作者报告局间进度可预测结果，但五个预注册复训种子均未显示正增益。", ("guard",)),
    ("DanZero / DanZero+", "https://github.com/" + _REPOS["danzero"],
     "e2b900b01096e0743de945f9963df35cd544f36d", "unknown",
     "本地曾核对测试目录中 DanZero 的特征编码，未复现 DanZero+ 的后续训练。", ("value",)),
    ("DanLM", "https://github.com/" + _REPOS["danlm"],
     "88a9f0e2c6104bc5be54ca04f8b5d64959e7d2c6", _DANLM_LICENSE,
     "本地曾核对 DanLM v1 的候选动作价值。许可证第 10 节仅允许非商业使用，商业用途需事先书面许可。",
     ("value",)),
    ("CardKS", "https://github.com/" + _REPOS["cardks"],
     "7085a424cc46104aedc6468bb93a8661e6ac8b40", "unknown",
     "本地记录含余牌结构研究项目的文件树，未核实专家数据、权重或许可正文。", ("structure",)),
    ("DanKS", "https://github.com/" + _REPOS["danks"],
     "2f529ccfd6283a8007cd4ec19aa9563b4de4b35b", "unknown",
     "CardKS 论文关联的掼蛋项目。所查文件树有多份许可，尚未逐项核实。", ("structure",)),
)

_TRIALS = {
    "value": ("用自生成单副的队伍净级分拟合本座合法动作价值。",
              "固定样本、特征和训练量，对照只学头游胜负", "净级分未提高或头游率退化"),
    "search": ("用内部策略排序合法候选，保留父版动作，把相同搜索预算集中到前列。",
               "相同候选、暗牌样本和时限下对照原分配", "收益来自额外耗时或漏掉保底动作"),
    "structure": ("评估出牌后的不重叠牌组、散张和可保留炸弹，校正候选次序。",
                  "冻结价值模型和预算，屏蔽余牌结构分", "仅减少估算手数，未提高单副净级分"),
    "partner": ("按对家公开余牌数和牌权调整让牌、接风与接管选择。",
                "屏蔽搭档特征，分别复查固定搭档和更换搭档", "收益只出现在同版本双座组队"),
    "posterior": ("用公开出牌和过牌给相容暗牌分配加权，过牌不排除有牌可压。",
                  "同一暗牌池对照均匀分配和打乱历史", "校准无改善或真实对局净级分未提高"),
    "guard": ("改选证据不足时回退冻结父版的合法动作。",
              "等预算关闭保护，用独立种子重训", "复训后优势消失或最差对阵退化"),
    "none": ("仅供研究，暂不生成候选。", "先核对规则和信息集", "缺少受支持的单项机制"),
}
_MATCH = {
    "value": r"danzero(?!\+)|danlm|guanzero|deep monte[ -]carlo|\bdmc\b|action value|动作价值",
    "search": r"danzero\+|\bmcts\b|tree search|candidate (selection|pruning)|搜索|候选筛选",
    "structure": r"cardks|danks|key[ -]structure|hand partition|余牌结构|拆牌",
    "partner": r"openguan[ -]?dan|partner|teammate|cooperat|搭档|协作|接风",
    "posterior": r"posterior|belief|theory of mind|opponent model|过牌|后验|暗牌",
    "guard": r"regression guard|predictive.{0,4}optimization gap|policy constraint|防退化|回退",
}


def match(text):
    if not re.search(TOPIC, text):
        return []
    return [key for key, pattern in _MATCH.items() if re.search(pattern, text)]


def hypothesis(record, knob, text):
    mechanism, control, falsifier = _TRIALS[knob]
    if "danlm" in text:
        gap = "DanLM v1 部分样例允许单张红桃级牌另报点数，本地单出只按级牌，须重建合法候选。"
    elif "cardks" in text or "danks" in text:
        gap = "按本地红桃级牌、同花顺和炸弹规则重新枚举组合，禁止套用其他牌种的候选或专家标签。"
    elif "openguandan" in text or "optimization gap" in text:
        gap = "外部多副赛的升级目标、进还贡和队伍配置不能直接移用。"
    else:
        gap = "须复核声明、接风、座位视角和结算，统一由本地裁判枚举合法动作。"
    result = dict(game="guandan", rules=RULES, rule_gap=gap + _TARGET, mechanism=mechanism,
                  controls=["冻结父版", "同牌、同级牌、同先手换队", control], falsifier=falsifier,
                  budget="仅用开发牌，服从调度器的单副数、搜索和耗时上限，不调用外部模型。",
                  stop="非法动作、泄露暗牌或超预算即停。按整副复核头游率、队伍净级分和最差对阵。")
    if record["family"] == "arxiv:2602.00676":
        # The paper names the project, but the offline index has no pinned project commit.
        result["project_url"] = "https://github.com/" + _REPOS["openguandan"]
    if record["origin"] == "seed" and record["code_license"] == _DANLM_LICENSE:
        result.update(rejection="许可证第 10 节限非商业用途，隔离第三方项目",
                      asset_rejection="商业使用需事先书面许可，未确认独立权重授权")
    return result


def summary(result):
    """Only aggregate counts and a fixed vocabulary may leave the local archive."""
    counts = Counter(c["knob"] for c in result["cards"] if c["eligible"])
    return dict(game="guandan", rules=RULES, added=result["added"], total=result["total"],
                cards=len(result["cards"]), eligible=result["eligible"], errors=len(result["errors"]),
                knobs={key: counts[key] for key in _MATCH})
