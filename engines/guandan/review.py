"""Offline V4/V5 review. Keep experimental decisions out of the V2 service."""
from projects.guandan.game import Observation
from . import policy, rerank, structure, tempo

METHODS = {
    "exact": "两人残局极小极大",
    "security": "三人残局 · 最坏分牌下的确定性保底级分",
    "bound": "已找到达到上界的路线",
    "sample": "同一批假设分牌的模拟级分",
    "tempo": "保留炸弹与争取牌权的启发式排序",
    "chain": "连续出炸",
    "partner": "让对家控牌",
    "finish": "立即走完",
    "forced": "唯一合法动作",
    "model": "V3 局部改选模型",
}


def _v4(obs):
    comparison = structure.compare(obs)
    if comparison:
        return comparison
    candidates = rerank.candidates(obs)
    if candidates:
        model = structure.prior()
        contrasts = rerank.contrasts(obs, candidates)
        selected = model.select(contrasts)
        values = {candidates[0]: 0}
        values.update({i: model.predict(x) for i, x in zip(candidates[1:], contrasts, strict=True)})
        return structure.Comparison((candidates[selected],), values, "model",
                                    f"以 V2 的选择为零点，按训练模型估计级分差。"
                                    f"预测提升至少 {model.margin} 才改选，未估动作留空。")
    return None


def analyze(obs: Observation, version="V5", include=None):
    if version not in ("V4", "V5"):
        raise ValueError("请选择 V4 或 V5")
    if include is not None and (type(include) is not int or not 0 <= include < len(obs.moves)):
        raise ValueError("动作编号无效")
    comp = tempo.compare(obs) if version == "V5" else _v4(obs)
    if comp is None:
        report = policy.analyze(obs, "net", include)
        report["method"] = "V4 沿用 " + report["method"]
        return report
    actions = []
    for i, m in enumerate(obs.moves):
        value = comp.values.get(i)
        if comp.mode == "exact":
            why = f"双方最优应对后，本队得 {value:+d} 级分。"
        elif comp.mode == "security":
            why = f"即使对方的分牌和应对都最不利，本队仍可保证 {value} 级分。"
        elif comp.mode == "sample" and value is not None:
            why = f"按相同分牌样本续打，平均 {value:+.2f} 级分。"
        elif comp.mode == "model" and value is not None:
            why = f"相对本手 V2 方案的预测变化为 {value:+.3f}。"
        elif comp.mode == "tempo":
            why = f"{m.label()}，本手排序分 {value:.2f}。"
        elif i in comp.best:
            why = comp.note
        else:
            why = "本次未估计此动作，无法据此判断损失。"
        actions.append(dict(index=i, value=value, reason=why))
    return dict(choice=comp.best[0], best_indices=list(comp.best),
                method=f"{version} · {METHODS[comp.mode]}", note=comp.note,
                exact=comp.mode in ("exact", "security"), actions=actions)
