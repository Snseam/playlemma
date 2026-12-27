# 掼蛋 V8 自研策略、暗牌估计与配对搜索

本目录只处理 GD108-v1 独立单副。训练、推理都不需要外部牌手的代码、权重、标签、牌谱或在线服务。自研包括特征、出牌先验、C++ 模拟器、训练和搜索。沿用本项目的 Python 裁判和可证明的双人残局求解器。开发时在固定对手上比较不同配置，学习器只读本方自对弈样本。外部对手仅供隔离的非商业研究评测，见[对局与复核](../../../benchmarks/guandan/v8/README.md)。线上服务配置未变。

## 在仓库根目录使用冻结牌手

使用 Python 3.12、NumPy 和支持 C++20 的 clang++。首次运行会按源码摘要在本机的 `research/guandan/cache/v8/` 编译动态库。下面这段推理不导入 PyTorch 或对手适配器。

```python
from pathlib import Path
from projects.guandan.game import deal
from research.guandan.v8.search import Search

path = Path("benchmarks/guandan/v8/a1/actor-2000.bin")
player = Search(path, 48, beta=.62, anchor=1., broad=True, critic=True)
obs = deal(123, 7).observe()
i = player(obs)
print(i, obs.moves[i].label())
```

输入是轮到者的 Observation，返回该座完整合法动作表中的下标。相同手牌、级牌、行动座和公开牌史会生成相同的采样随机数。真实发牌种子和他人的手牌不进入推理。支持完整的本副牌史，不接受进还贡或抗贡局。只用策略时可改为 `research.guandan.v8.native.Actor(path)`，该配置的对局表现应单独衡量。

### 冻结配置对应哪些权重

三个文件放在同一目录，共 23,206 个 float32 参数，92,824 字节。文件格式为小端连续数组，校验值见[冻结记录](../../../benchmarks/guandan/v8/protocol.json)。

| 文件 | 参数量 | 训练任务 |
|---|---:|---|
| actor-2000.bin | 1,104 | 64 维特征、16 个 ReLU 单元和线性跳连，对每个动作学习先验的修正量 |
| belief.bin | 48 | 由公开牌史推断未知牌在其余座位间的分配合理性 |
| return.bin | 22,054 | 160 → 96 → 64 → 6 的 SiLU 网络，预测六种有符号团队级分的分布 |

## 从自对弈到决策

1. **动作与策略**　[cards.hpp](cards.hpp) 维护两副牌、级牌、配牌、接风和名次。对相同牌型与点数优先少用配牌、保留同花顺潜力，缩小花色组合。每次出牌在 Python 端按完整动作表定位并校验。原生候选只取代表，可能漏掉更优的花色、配牌用法或声明。[policy.hpp](policy.hpp) 根据出牌后松张、估计轮数、控制牌、炸弹和队友余牌等给出先验。估计轮数采用贪心分解。可直接出完时优先出完。
2. **配对策略梯度**　[selfplay.cpp](selfplay.cpp) 从相同发牌启动两条随机续局，双方共用当前策略，分别累计动作对数概率梯度。以团队净级分加头游方指示量为回报，两条轨迹互做基线。[train.py](train.py) 用一、二阶动量更新并保存滑动平均权重。两次独立初始化各 2,000 步 × 192 副 × 2 条轨迹，合计 1,536,000 局。a1、a2 各自训练耗时 228.9 和 226.0 秒，正式比赛只用 a1。
3. **暗牌估计**　[posterior.cpp](posterior.cpp) 从 a1 自对弈中构造一组真实余牌分配和七组满足余牌数的随机分配。[belief.hpp](belief.hpp) 将过去的出牌加回假设手牌，按各座最近最多七次行动提取特征，过牌只作为软证据。[fit.py](fit.py) 在 10,400 副的 102,881 组样本上训练条件逻辑回归。另 1,300 副 12,720 组的八选一准确率 94.48%（并列分摊）。这个指标只反映与随机干扰项的区分能力，无法据此估算真实牌桌猜中整手牌的概率。
4. **动作价值**　[counter.cpp](counter.cpp) 在同一局面、同一真实分配下分别走策略首选和另一个动作，再用同一策略各自续完。每副最多 16 组，41,600 副生成 641,414 组训练样本，另 4,160 副生成 64,164 组验证样本。训练输入只含该座可见特征，终局才产生监督信号。[value.py](value.py) 使用六分类交叉熵加 0.19 倍两动作效用差均方误差。效用取净级分加其符号。训练 15 轮，按验证误差选第 11 轮，均方误差 7.2368，恒预测零差值为 7.6521。
5. **在线推演**　[search.py](search.py) 与 [search.cpp](search.cpp) 先用策略分加 10 倍预测效用重排。按剩余总张数选最多 5、7 或 9 个不同动作，跟牌时可补入过牌或炸弹，最终最多 9 个。未知牌按物理张数分配，随机交换不同座位的牌，按 0.62 倍暗牌打分差进行 Metropolis 接受。各候选共用同一批假设，每条链最多六个样本。余牌总数大于 75 时采 24 个世界，33 至 75 张采 48 个，至多 32 张采 96 个。只剩两人时，余牌可由公开信息唯一恢复，优先调用[残局求解器](../../../engines/guandan/endgame.py)，限 16 张、12,000 节点，未取到证明则在唯一分配上继续。
6. **最终选择**　模拟中的每座都用自己的手牌和当时公开信息，按 a1 快速策略续到分数确定。相对重排首选，比较配对效用差均值加 0.24 倍预测差，扣除 0.015 倍排序分落差、0.24 倍样本标准误估计及 0.02。只有正改进才换着。链内样本相关，标准误仅用于调节决策。有限采样、动作抽象和续局策略偏差都可能造成误判。除有证明的残局外，不能宣称全局最优。

## 独立复训

从仓库根目录、空的本机 V8 缓存开始。数值库限制单线程。只在训练价值网络时需要 PyTorch，本轮用已安装的 CPU 环境 Python 3.12.11、NumPy 2.3.0、PyTorch 2.7.1、Apple clang 21。不同平台和数值库的舍入差异可能累积。

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
python3.12 -B -m research.guandan.v8.train a1
python3.12 -B -m research.guandan.v8.fit a1
python3.12 -B -m research.guandan.v8.collect
python3.12 -B -m research.guandan.v8.value
# 第二个随机种子只复训策略和暗牌估计
python3.12 -B -m research.guandan.v8.train a2 --seed 88100124
python3.12 -B -m research.guandan.v8.fit a2 --seed 88150003
```

产物写入 `research/guandan/cache/v8/a1`、`a2`，已有训练目录和权重受覆盖保护。可逐个比对 [a1](../../../benchmarks/guandan/v8/a1/) 与 [a2](../../../benchmarks/guandan/v8/a2/) 中的模型、计划和日志。a1 策略种子 88100123，暗牌训练和验证分别 88150001、88150002。反事实样本生成从 88500123 和 88600123 开始，按 256 副一批。价值网络种子 88550101。a1 的 refit.json 记录在完善动态库缓存依赖追踪后重新拟合暗牌模型，权重摘要未变。原始样本可按 counter.json 复现，无需分发。模型运行不依赖这些训练缓存。
