# DDZ54-call-v1 叫分与出牌训练

[策略模块](ddz_policy.py)沿用教学端的 [V4.1](../engines/doudizhu/endplay.py)、[compact](../engines/doudizhu/compact.py) 和随包的 [compact.json](../engines/doudizhu/compact.json)。只训练原模型排在前列的动作之间的选择，不修改原权重。训练和出牌均不访问网络、第三方模型、验收牌或生产数据库。

```python
from evolution import ddz_policy as ddz
from projects.doudizhu.rules import deal

parent = ddz.baseline()
candidates, stats, proxy = ddz.fit(parent, [], 57, scope="value")
view = deal(880).actor()
for model in [parent, ddz.anchor(), *candidates, proxy]:
    ddz.validate(model)
    print(model["schema"], ddz.choose(view, model))
print(stats["calibration"])
```

## 模型与动作

- `baseline()` 返回零权重的 `ddz-v4.1-residual-1`。现任和训练候选共用此格式，JSON 往返后可直接再次训练。`anchor()` 返回固定的 `ddz-v1-1`，对应教学快速档 V1，权重列表为空，只作对照。
- 模型严格包含 `rules`、`schema`、`weights`。规则必须为 `DDZ54-call-v1`。V4.1 按下表的顺序存放七组系数，每组按 [FEATURES](ddz_policy.py) 的顺序存放 20 个绝对值不超过 20 的有限数。布尔值、未知字段、非法版本或维数均触发 `ValueError`。
- `choose(view, model)` 只接收行动者的 [View](../projects/doudizhu/rules.py)，返回 `view.actions` 的整数下标。裁判负责持有完整手牌、执行动作和结算。模型及统计不包含牌谱、发牌种子或手牌。

| 权重分组与统计键 | 划分依据 |
| --- | --- |
| `bid` | 尚未定地主，按自己 17 张牌和公开叫分决策 |
| `landlord_opening`、`landlord_middle`、`landlord_endgame` | 地主余牌分别为 14–20、8–13、1–7 张 |
| `farmer_opening`、`farmer_middle`、`farmer_endgame` | 农民余牌分别为 14–17、8–13、1–7 张 |

只有一个合法动作时直接执行。可以一手出完，或三座合计只剩 13 张以内时，V4.1 模型全程沿用原版选择，覆盖 [13 张内的保胜证书](../engines/doudizhu/proof.py) 和 [8 张内的公开残局分析](../engines/doudizhu/worlds.py)，包括搜索未完全证明的局面。

其余局面按原生得分降序保留前四项，同分优先原动作顺序。叫分用原版控制力门槛与合法报价的评分，只考虑距离首选至多 1 分的动作。出牌使用 compact 的全部合法动作评分，只保留距离首选至多 0.65 的动作。分差是原模型的排序尺度，没有胜率含义。若 NumPy 可用，直接用原特征、原权重和双精度矩阵运算加速，候选分数极接近时回到原版逐项求和。无 NumPy 时使用标准库原版评分。

重排使用相对原首选的特征差，包括归一化原生分差、叫分与手牌控制力、拆组、余牌、炸弹储备、让牌、队友接手和封堵对手。每个备选需额外克服 0.025 的固定成本及归一化原生分差的 0.10 倍。同分保留首选。

## 训练样本与信息边界

`fit(parent, examples, seed, *, scope=None)` 返回候选列表、训练统计和对手代理。输入的 `examples` 是至多 64 条记录的列表。每条严格包含整数 `seed`、外部座位整数 `seat`（0–2）和动作下标列表 `moves`。**调用方先核验研究与训练双授权、单一外部座、非练习及自然完赛。** 模块逐手重放，拒绝非法动作、未完赛及结算后追加的动作。

1. 仅从外部座结算得分为正的牌局提取数据。农民队友先出完也算该外部农民获胜。仅外部座本人的菜单内示范用于拟合代理，只有最终与它敌对的负分平台座进入反事实比较。同边平台座两处都不采样。叫分时尚无阵营，最终分数只用于筛选，后续决策只看当时的观察。
2. 每轮 52 副自博弈，三座均使用现任。发牌使用独立的高位种子，避开平台低位空间以及所有输入种子和它们的正负别名。每副每组最多抽一处比较，所有可重排位置都进入校准。每副外部败局最多抽叫分和一方三个出牌组，优先代理分歧及结构、协作或封堵差异。无可用示范时以 V1 为代理。
3. 每个位置用原局和两次独立重配，各在同一副牌上比较现任与一个备选。自博弈原局的现任路线复用已知结算。外部局两条路线都重新续打，代理只控制原外部座。即使改叫导致地主变化，也始终比较原行动座的结算。
4. 叫分时从未见的 37 张中同时重发另两座和三张底牌，保留已公开的报价、当前最高分和最高叫分者。定地主后，沿用公开底牌、出牌史、当前牌权和各座余牌数。农民观察中，先扣除地主本人已打出的对应底牌，再把其余必持底牌留给地主。其他未见实体牌随机分配。每次检查重建的行动者观察完全一致。该采样未按历史动作概率加权，不能据此推断真实暗牌。
5. 每条路线的座位分截到 [−12, 12]，胜、流局、负分别计 1、0.5、0。三组配对差均值只产生一条训练标签。一次训练最多比较 364 个自博弈位置和 256 个外部位置，共至多 3,356 条额外续打分支。此上限约束计算量，实际耗时随机器和牌型变化。

## 保守校准与统计

每组以现任系数为中心做岭回归，尝试净分目标和净分加三倍胜负变化的混合目标。可选的 `scope` 额外尝试限定特征的净分候选，允许 `structure`（结构）、`partner`（协作）、`guard`（防守）和 `value`（动作价值）。先限制特征，再统一调整改选成本。

每组相对现任的实际改选上限分别为校准决策数的 1%、2% 和 1%，向下取整。超过预算时收缩到现任，零预算或无标签信号的组直接保留现任。整个校准集上与现任或先前候选行为相同的模型会被去重，候选列表可以为空。这些比例只约束本轮校准集。

- `external_games` 计输入牌局，`external_losses` 计外部胜局，`external_positions` 计敌对平台座采样数。`selfplay_games` 和 `selfplay_positions` 分别计自博弈牌局和抽取的位置。`label_worlds` 为 3。
- `stages` 展开各组采样、代理拟合、校准、改选和候选分歧。`calibration` 与候选同序，列出目标、上限及各组在全部校准菜单上的实际改选数。`candidate_changes` 只在抽样比较的位置计数。
- 代理供开发对战使用。训练统计和小样本回归不证明候选变强，晋级另需独立验收。

## 离线复核

```sh
uv run --offline --no-project --python 3.12 --with numpy==2.3.5 python -B -m unittest evolution.test_ddz_policy projects.doudizhu.test_game
```

[隔离测试](test_ddz_policy.py)使用合成牌谱，核对原生排序、证书、叫分和农民的配牌边界、负分座筛选、三组同牌反事实、JSON 复训和改选上限。另在独立的 13 副牌上让每个候选轮换三座，检查相对现任的平均原始净分差大于 −1、获胜比例差大于 −20 个百分点，仅拦截严重退化。
