# Engines · 对弈引擎

[三款游戏的网页服务](../services/)通过同一套[适配器](../adapters/)调用各自的裁判和策略。[掼蛋](guandan/)标准档使用 V2，[斗地主](doudizhu/)标准档与快速档现已升级至第一方自研原生 C++17 **V9（`DDZ54-V9.0`）**（历史 V4.1/V1 基线保留于同目录用于对照复核）。训练实验和对战结果见[评测目录](../benchmarks/)。

## 跑得快

PP45 的默认通用对照是 **V12 deep**。需要较低延迟时先试 V11。执行 `make build` 后，进入 `projects/pp45` 运行下面的 Python 示例。

```python
from pp45.engine import deal
from pp45.player import View, label
from v12.deep import choose

state = deal(743000617)
view = View.from_state(state)
action = view.actions[choose(view)]
print(label(action))
```

裁判持有完整状态。玩家只取得自己的手牌、对方余牌数、公开历史和合法动作等可见信息，返回合法动作下标。与人对弈时，隐藏对手手牌和发牌种子。

| 对弈名 | 调用 | 用途 |
| --- | --- | --- |
| `win`、`net`、`balanced` | [make_player(goal)](pp45/) | 先出完、期望净分或综合效用。对手报单且己方不超过 8 张时精算。 |
| `v11` | [v11.player.choose(view)](../projects/pp45/v11/player.py) | 较低延迟 |
| `pure`、`strict`、`time` | [v12.player.choose(view, mode)](../projects/pp45/v12/player.py) | 纯网络、限定搜索量、共同平均耗时上限 |
| `deep` | [v12.deep.choose(view)](../projects/pp45/v12/deep.py) | 按完整 K48 平均耗时单独配置的基线 |
| `specialist` | [v13.compact.Specialist()](../projects/pp45/v13/compact.py) | 定向检验 deep 的弱点 |
| `safe`、`guard`、`pool` | [league13.player.League(tag)](../projects/pp45/league13/player.py) | 不同历史对手训练比例下的残局策略 |
| `adaptive` | [league13.adaptive.Adaptive()](../projects/pp45/league13/adaptive.py) | 根据两种暗牌估计的分歧切换残局策略 |

三目标入口和表中最后三行返回可调用的玩家实例，构造后使用 `actor(view)`。每个进程内顺序调用，避免多线程同时共享原生推理状态。历史模型见 [V9](../projects/pp45/compact/PLAYER.md) 和 [V10](../projects/pp45/v10/PLAYER.md)。

[同牌换座](../arena/) · [版本对比](../benchmarks/)
