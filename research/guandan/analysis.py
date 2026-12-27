"""Exact pre-deal counts and a separate empirical check of opening action volume."""
from collections import Counter
from fractions import Fraction
from math import comb
from statistics import mean, median

from projects.guandan.cards import legal, wild
from projects.guandan.game import deal


def probability(k, copies):
    return Fraction(comb(copies, k) * comb(108 - copies, 27 - k), comb(108, 27))


def formulas():
    distribution = [probability(k, 2) for k in range(3)]
    assert sum(distribution) == 1
    # Missing j designated faces excludes both copies of each face. In a
    # five-rank suited window inclusion-exclusion handles repeated copies.
    suited = Fraction(sum((-1)**j * comb(5, j) * comb(108 - 2*j, 27)
                          for j in range(6)), comb(108, 27))
    return {
        "四座实体牌分法": comb(108, 27) * comb(81, 27) * comb(54, 27),
        **{f"持{k}张红桃级牌": p for k, p in enumerate(distribution)},
        "本人持四王": probability(4, 4),
        "自然四张以上的点数期望": 13 * sum(probability(k, 8) for k in range(4, 9)),
        "自然同花顺窗口数期望": 40 * suited,
        "单下抗贡": Fraction(comb(27, 2), comb(108, 2)),
        "双下抗贡": Fraction(comb(54, 2), comb(108, 2)),
    }


def opening_actions():
    rows = {i: [] for i in range(3)}
    kinds = Counter()
    for i in range(65):
        state = deal(46001 + i, 2 + i % 13)
        for hand in state.hands:
            actions = legal(hand, state.level)
            assert len(set(actions)) == len(actions)
            rows[hand.count(wild(state.level))].append(len(actions))
            kinds.update(m.kind for m in actions)
    return rows, kinds


if __name__ == "__main__":
    for key, value in formulas().items():
        print(key, value, "" if isinstance(value, int) else f"≈ {float(value):.8f}")
    data, kinds = opening_actions()
    for n, counts in data.items():
        print(f"红桃级牌 {n} · 样本 {len(counts)} · 合法动作均值 {mean(counts):.1f} · "
              f"中位数 {median(counts)} · 最大 {max(counts)}")
    print("动作计数", kinds)
