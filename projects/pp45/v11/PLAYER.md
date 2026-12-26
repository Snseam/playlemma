# PP45 V11 离线出牌

需要 Python 3.12、NumPy 和支持 C++17 的 clang++ 或 g++。在解压目录执行以下命令。首次构建在空目录生成本机动态库。无需联网、CUDA、PyTorch 或 Kuapao 权重。

```sh
python3 -B -m v11.player --build
python3 -B -m v11.player --seed 664001001 --seat 1
```

第二条命令让 V11 换座对 V9 演示一局。示例命令逐手打印当前行动者的牌，实际接口只接收当前一方可见的手牌、对方余牌数、历史及合法动作。

```python
from pp45.engine import deal
from pp45.player import View
from v11.player import choose

state = deal(664001001)
view = View.from_state(state)
action = view.actions[choose(view)]
state = state.play(action)
```

返回值是传入的合法动作序号。用同一裁判产生动作顺序，不能截断或自行重新排序。首次加载校验策略和三个权重。每个进程内串行调用，批量对局使用独立进程。计时可把 OPENBLAS_NUM_THREADS、VECLIB_MAXIMUM_THREADS、MKL_NUM_THREADS 和 OMP_NUM_THREADS 设为 1。

策略在对手剩 6 张以内时加深推演，按其公开行动重新分配相容手牌的概率。已知手牌、未见牌与过牌约束决定可行范围。它不会读取对手底牌，也不保证每局获胜。V11 只验证了本项目的双人 45 张规则。
