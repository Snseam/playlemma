# PP45 历史联盟与抗反制实验

在解压根目录使用 Python 3.12、NumPy 和 clang++。先执行 `python3 -B -m v12.deep --build`。首次构造玩家会补编译本地库，推理不需要网络或 T4。每个进程使用一个玩家实例。

```python
from league13.adaptive import League, Adaptive
from pp45.engine import deal
from pp45.player import View, label
actors = [League(), Adaptive()]
s = deal(751500001)
while s.winner is None:
    v = View.from_state(s)
    move = v.actions[actors[v.seat](v)]
    print(v.seat, label(move))
    s = s.play(move)
print(s.scores)
```

League() 使用冻结的 safe 网络。League('guard') 和 League('pool') 是历史对手占 6% 和 20% 的对照组。Adaptive() 在对手仅剩一张，或两种估计的暗牌分布差异较大时保留 Specialist。均为实验版本。V12 deep 和 Specialist 的入口仍是 v12.deep.choose 和 v13.compact.Specialist()。

完整实验包中，先运行上述编译命令，然后用 `python3 -B -m league13.recheck` 与 `python3 -B -m league13.check_next` 重新复盘两次比赛，`python3 -B -m league13.testgame test` 重新计算 48 个残局的最佳反应。最终服从包根目录的 SHA256SUMS.json。重训须复制到独立工作目录，保留冻结输入和版本。将 league13_data/pack 复制为工作目录的 pack，把 league13/gpu_train.py 和 league13/ablation.py 放到工作目录，在有 PyTorch CUDA 和 nvidia-smi 的设备上依次运行两份脚本。它们默认在当前目录写入 league13_data。GPU 浮点并行归约可能有微小差异。
