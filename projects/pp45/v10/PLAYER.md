# 在 Mac 上运行 PP45

解压后进入包含 `v10/`、`compact/` 的文件夹。需要 Python 3.12、NumPy 和 Apple Command Line Tools。第一次使用时编译本地推理库并自动走完一局。

```sh
python3 -B -m v10.player --build --player L-deep
python3 -B -m v10.player --player M-deep --seed 649100002
```

每局 0 号座位用指定模型，1 号座位用冻结的 V9。输出包括各自当时的手牌和选择。离线可运行，无需云端账号或第三方对手权重。训练和统计包里的首选模型为 L-deep，轻量候选为 M-deep，V9 仍是直接交锋更强的基线。

已有 PP45 裁判可以直接使用下面的接口。先运行一次上面的编译命令。只把当前玩家可见的信息送给出牌函数，返回值是合法动作的下标。批量对局建议用多进程，每个进程内单线程推理。

```python
from pp45.engine import deal
from pp45.player import View
from v10.player import choose

state = deal(649100003)
view = View.from_state(state)
action = view.actions[choose(view, 'L-deep')]
state = state.play(action)
```

`L-deep` 为 1,402,723 参数根网络，上限 24 份相容暗牌、3 个候选。`M-deep` 为 467,555 参数，上限 26 份、3 个候选。两者共用 27,265 参数的快速续打模型。V9 的原参数和权重随包保留。两款 V10 的开发配置和权重摘要都在 `v10_data/devspec2.json`，轻量包只附带上述两款 V10 的权重。
