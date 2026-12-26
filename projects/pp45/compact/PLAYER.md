# PP45 双人跑得快 · V9 本地选牌

这个包用于离线对局和复盘。Python 3.12 以上、clang++、C++17 即可。本次验证机器为 macOS arm64。无需联网、Codex、PyTorch、NumPy 或任何对手权重。请在包含 compact 文件夹的目录运行。

```sh
python3 -B -m compact.standalone --build
python3 -B -m compact.standalone --seed 131173008 --play
```

第一条编译自己的两个网络并验证权重。内置示例手牌为 44777889JJQQKK2，首选对 88。第二条展示两边用 V9 打一局，打印双方牌仅供单机复盘。

## 接入程序

```python
from pp45.engine import deal
from pp45.player import View, label
from compact.standalone import choose

state = deal(131173008)
while state.winner is None:
    view = View.from_state(state)
    index = choose(view)
    move = view.actions[index]
    print(view.seat, label(move))
    state = state.play(move)
print(state.winner, state.scores)
```

裁判负责完整 State 和合法动作。给模型的 View 包含有序的自己手牌、对手余张、座位、当前要压的牌、本方和对方生效炸数、历次公开动作和合法动作。历史需从本副开头完整提供。暗牌由策略按规则抽样。传入完整 State 会报错。T 为 10，A 为 14，2 的内部比较值为 16。45 张牌中有 3 个 K、1 个 A、1 个 2，每人 15 张，其余 15 张不入局。

权重 v8-6.bin 用于当前可选动作排序，small-5.bin 用于模拟续打。两套参数均在本地训练，离线预训练用过 Kuapao 教师输出。实战推理不需要上游模型。首层网络保留最多 3 个候选，再用至多 34 组共同暗牌推演到底。模型分差大于 0.21 的动作先剔除。可出完时优先检查有保证的炸分，对方报单时枚举合法实体牌。被选的网络输出没有胜率含义。

接口用进程内锁保护原生缓存。并发多桌可用独立进程。策略确定性依赖牌局历史、相同出牌排序、浮点和 Python 随机采样实现。该版本通过对 PP45 适配 K8 的固定平均用时测试，尚无全局最优保证。请勿把旧牌局的参考选择当作实战必胜承诺。
