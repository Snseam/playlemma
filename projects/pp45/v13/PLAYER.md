# V13 Specialist 离线出牌

在解压根目录使用 Python 3.12、NumPy 和 clang++。首次运行 `python3 -B -m v12.deep --build` 生成 V12 的原生库并演示一局。V13 在第一次构造时会编译推断所需的附加模块。日常对弈不需要 T4、Kuapao 权重或网络。

```python
from v13.compact import Specialist
from pp45.engine import deal
from pp45.player import View, label
actor = Specialist()
s = deal(740000001)
while s.winner is None:
    v = View.from_state(s)
    action = v.actions[actor(v)]
    print(v.seat, label(action))
    s = s.play(action)
print(s.scores)
```

默认面向冻结 V12 deep。己方每步只接收 View，返回合法动作下标。对手尚有 4 张以上时沿用 V12 deep。残局用定向训练的两个估计器重新分配相容手牌概率。两张对手且己方至多三张时，在没有直接走完的情形下，枚举所有相容牌，对每个假想对手按其所见调用冻结 deep，然后按公开回应合并。这个步骤可能耗时较长，未设超时。真实对手不同时仍使用同一个模型。多桌并行用独立进程。

完整版可执行以下命令。对局复核需要先完成上述编译。策略复算以原 Mac 为准，其他架构的浮点舍入可能改变极接近的排序。

```sh
python3 -B -m unittest v13.test_response
python3 -B -m v13.resources
python3 -B -m v13.parity
python3 -B -m v13.verify
python3 -B -m side_v13.check
```

训练代码供独立副本复现使用。v13.train 读取 traces.gz 并拟合分阶段模型。v13.label 与 v13.distill 在有 CUDA 和 PyTorch 的 T4 上运行，先构建 gpu.bulk、gpu.sample_fast 及 v11.posterior，输出需用空的 label 和 fast 路径。环境传输脚本只适用于原机，避免在其他设备触发传输。训练日志、分片哈希、原始开发轨迹与正式比赛均已随完整版提供。保留的 T4 初次失败记录只作为诊断，实际重标使用 v13.label。重新训练不能覆盖冻结测试权重。
