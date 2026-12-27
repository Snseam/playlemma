# Arena · 同牌换座

[进入三款游戏的牌桌](../services/)对弈、逐手复盘。多方实验请看[掼蛋同牌换队](../benchmarks/guandan/)和[斗地主三座轮换](../benchmarks/doudizhu/)。

## 跑得快双人对照

在仓库根目录执行。每次固定同一副手牌和起始座位，两名玩家交换座位各打一次。A 的分数始终按 A 的视角记录。

```sh
make demo ARGS="--moves"
make demo ARGS="--a v11 --b safe --seed 751500001"
make demo ARGS="--a net --b win --seed 873000001 --moves"
make demo ARGS="--a balanced --b deep --seed 873000002"
```

可选玩家见 [Engines](../engines/)。构建完成后可以直接执行 `python3 -B arena/pp45_match.py --help`。

## 在第十手暂停

默认种子 `743000617` 取自 V13 正式赛 A 批（`projects/pp45/v13_data/formal/deep-A.jsonl`，可通过 `scripts/fetch_assets.py fetch --group pp45-archive` 拉取）。A 使用 deep，B 使用 specialist。两局开头从出牌座位观察，依次为

```text
顺 34567 → 顺 56789 → 顺 89TJQ → 过 → 单 3 → 单 Q → 过 → 单 6 → 单 T
```

第十手，deep 出 Q，specialist 出 K。两局都是 specialist 先走完，A 分别获得 −3 和 −2。这里特意挑了存在分歧的一副牌，适合逐手分析。整体实力请看 [全部样本](../benchmarks/)。

[对弈程序](pp45_match.py) · [换座测试](test_pp45_match.py) · [跑得快主页](../projects/pp45/)
