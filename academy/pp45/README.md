# PP45 报单训练 · 100 题

这套题训练在双人 45 张跑得快的报单残局中，根据公开信息比较候选动作。每题都可由一副完整发牌合法重放到达，对手剩一张，己方剩 2—8 张。默认目标是最大化期望新增净分。

题库用于开发训练。它没有真人学习效果数据，不能作为已经提高玩家水平的证据。题面、答案、生成方法均已公开给开发者，后续真人未见测验须另行生成和冻结，按整副牌隔离，不能重复使用这 100 题或同副牌的其他时刻。

## 开始练习

从仓库根目录运行，使用 Python 3.12，仅需标准库。命令不调用模型或联网。

```sh
python3.12 -B academy/pp45/train.py practice --count 5
python3.12 -B academy/pp45/train.py practice --count 5 --objective win
python3.12 -B academy/pp45/train.py practice --count 5 --objective balanced
python3.12 -B academy/pp45/train.py practice --count 10 --shuffle 2 --record work/pp45-practice.jsonl
```

`--shuffle` 只改变练习顺序。可用 `--id pp45-8d39343579a2a0` 定位一题，换目标后重复作答。题目不显示本局实际暗牌或发牌种子。程序在提交合法动作编号和一句理由后才载入答案并展示讲解。`q` 退出，答题记录只有指定 `--record` 时才写入。每道已提交的题立即追加保存。末尾报告最优题数和平均目标遗憾值。

仓库使用者可以自行打开答案文件，所以这里的盲练指界面先答后看，不提供防作弊隔离。题面文件可单独交给出题程序。不要把答案文件或生成器输入一并交给受测代理。

## 规则与三种目标

遵循原 PP45 裁判 `projects/pp45/pp45/engine.py`。T 表示 10，2 最大。对手报单时若出单张必须出当前最大牌，能管必管。四带没有炸弹分。有效炸弹另计 10 分，先出完者收对方剩牌分。题面显示的已生效炸弹分是各动作共同常数，本题只计从当前起新增的净分。

| 参数 | 主目标 | 遗憾值单位 |
| --- | --- | --- |
| `net` | 期望新增净分 | 分 |
| `win` | 先出完概率 | 概率差，0—1 |
| `balanced` | 期望新增净分＋3×期望胜负符号 | 综合效用 |

胜负符号为先出完＋1，否则−1，所以 `balanced = net + 3 × (2 × win − 1)`。这三个目标分别优化后续打法，不能从净分目标下的胜率列直接推导胜率目标的最优动作。每个动作行的胜率和净分，均属于该目标最优续打的同一策略。

所有主目标并列最优动作都判正确。保存的 `choice` 仅用于确定性展示，`net` 并列时选先出完率更高的动作，`win` 并列时选净分更高的动作，`balanced` 并列时选净分更高的动作，仍并列取原裁判合法动作表中最小下标。后续决策采用同一规则。

默认相容分布只按己方手牌、完整公开出牌历史、能管必管和报单限制，枚举所有相容的未见实体单牌。重复点数保留实体重数，每张等权。这个分布忽略对手主动选择的行为概率，也没有声称是某个真人对手的校准后验。

对手只有一张时，一次能压住的回应会结束游戏，不能压时被迫过牌。过牌后保留相容范围再决策。求解器先汇总不可区分世界的收益，再选动作，不提前知道对方真实牌。它对上述有限分布精确求解，不能推广成整局最优保证。

## 数据文件与对接

- `data/questions.jsonl` 保存 100 行题面。没有解答、相容牌范围、难度标签、每题种子或真实对手手牌。
- `data/answers.jsonl` 按相同顺序保存答案、分数、相容实体牌、三目标解和逐动作讲解。
- `data/manifest.json` 保存生成范围、题目覆盖与两文件 SHA-256。范围用于开发者确定性复现，未建立逐题种子映射。
- `REPORT.md` 记录本轮实测结果和限制。

题面结构如下，所有历史座位都规范为当前出牌者 `me=0`、对手 `opponent=1`。

```json
{
  "schema_version": 1,
  "id": "pp45-题面摘要",
  "rules": "qsai2_pp45_v1",
  "hand": "排序后的点数",
  "opponent_count": 1,
  "target": null,
  "history": [{"actor": "me", "move": {"kind": "single", "cards": "3", "rank": 3}}],
  "secured_bombs": {"me": 0, "opponent": 0},
  "actions": [{"id": 0, "kind": "single", "cards": "K", "rank": 13, "label": "单K"}]
}
```

每个答案的 `objectives.net`、`objectives.win`、`objectives.balanced` 均含 `optimal_action_ids`、`choice`、`best_fraction`、`action_values`。动作行字段为 `id`、`value`、`fraction`、`expected_net`、`expected_net_fraction`、`win_probability`、`win_probability_fraction`、`regret` 和 `regret_fraction`。分数字符串是精确值，可传给 `fractions.Fraction`，浮点列只用于展示。主目标最优下标不受辅指标打破并列影响。

```python
from academy.pp45.train import HERE, load_jsonl, view_from_question, solve

questions = load_jsonl(HERE / "data/questions.jsonl")
view = view_from_question(questions[0])  # pp45.player.View，仅公开信息
answer = solve(questions[0])           # 本地精算全部三个目标
print(answer["objectives"]["net"]["optimal_action_ids"])
```

批量评分读取 JSONL，每行如 `{"id":"实际题号","action_id":0,"objective":"net"}`。允许缺省 `objective`，采用命令指定目标。

```sh
python3.12 -B academy/pp45/train.py grade work/answers.jsonl --objective net
```

## 生成与验证

```sh
python3.12 -B academy/pp45/train.py verify
python3.12 -B -m unittest discover -s academy/pp45 -p 'test_*.py' -v
python3.12 -B academy/pp45/train.py generate --output work/pp45-regenerated
cmp academy/pp45/data/questions.jsonl work/pp45-regenerated/questions.jsonl
cmp academy/pp45/data/answers.jsonl work/pp45-regenerated/answers.jsonl
cmp academy/pp45/data/manifest.json work/pp45-regenerated/manifest.json
```

普通轨迹从 `880000001` 开始扫描，另安排保炸搜索和指定公开历史的构造题。每副至多取一个局面，剔除原第一课的 `3457777`。按手牌、当前目标和相容实体牌范围去重，避免仅换历史文字或已生效炸分重复出题。抽取时先覆盖少见最优牌型、目标冲突、并列与四带候选，再按动作数量轮流补齐三档难度。难度只是动作数分档，尚未经真人校准。

题库包含 12 道按指定出牌次序构造的题，编号见 `manifest.json` 的 `targeted_ids`。其中 4 道四带三、4 道飞机和 4 道应对单张的题，都由完整发牌和合法轨迹生成。普通轨迹使用六种固定合法出牌风格。另从 `880020001` 起用保炸搜索补充稀有残局。这一构造器能查看完整状态来寻找合法到达路径，用于生成教学情境。题面导出后丢弃实际对手手牌与逐题种子，求解和评分只读取公开视角。构造器不作为公平对弈智能体或强度证据。

验证器逐题重算三个目标，核对摘要和合法动作表，对每种相容对手点数重建双方初始 15 张并通过原裁判重放完整历史，再与原净分精算器逐动作核对。单元测试还用原裁判逐世界执行后续动作，独立检查全部 100 题的三目标收益、并列处理、非法提交和先答后看。

本轮没有修改原裁判或冻结归档。完整题库生成的默认输入和摘要可用于重复复现，真人未见测验应选全新、不重叠的发牌范围并独立保管答案。
