# PP45 V12 离线对弈

Python 3.12、NumPy 和支持 C++17 的 clang++，在解压根目录运行。初次构建会生成本地原生库。无需连接训练机，无需 Kuapao 权重。

```sh
python3 -B -m v12.player --build --mode pure
python3 -B -m v12.player --mode strict
python3 -B -m v12.player --mode time
```

```python
from pp45.engine import deal
from pp45.player import View
from v12.player import choose
state = deal(728000001)
view = View.from_state(state)
move = view.actions[choose(view, "pure")]
```

接口仅接收当前玩家的公开观察，返回合法动作下标。原生缓存由进程共享，同进程通过 choose 串行调用。多副并发请使用独立进程。三个档位均从各自冻结协议读入配置。

- pure 用 59,649 参数网络直接出牌。确认赛中双方都关闭搜索、额外终局判断和对手行为加权。
- strict 用相同网络排前五，每手最多 48 个共同暗牌样本，27,265 参数学生模型续打。单张精确枚举，能直接出完时直接出。
- time 复用 V11 的前盘排序，按对手余牌切换网络，使用新的续打模型、残局加权和单张求解。计时是机器上实测的均值上限，没有硬中断。

本包只含离线对局所需材料。用于训练、对弈和复核的记录见完整版。
