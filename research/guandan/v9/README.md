# 掼蛋 V9 无搜索牌手

V9 面向 GD108-v1 独立单副，入口是 [Player](ensemble.py)。输入仅为轮到者的 Observation，输出为裁判当前动作表中的下标。实战没有暗牌采样、模拟续局、递归求解、对手模型或在线更新。离线训练使用本项目 V8 的自对弈与推演。完整牌谱、对手版本与验收方法见[独立评测](../../../benchmarks/guandan/v9/README.md)。

## 最小用法

在仓库根目录通过 Python 3.12 和支持 C++20 的 clang++ 运行。首次调用会在本机 `research/guandan/cache/v9/` 按源码摘要编译动态库。

```python
from projects.guandan.game import deal
from research.guandan.v9.ensemble import Player

player = Player()
state = deal(91480001, 10)
while state.turn is not None:
    state = state.play(player(state.observe()))
print(len(state.history), state.order)
```

本机验证为 73 步，名次按零基座位为 (1, 0, 3, 2)。不接受进还贡或抗贡局。调用方应传入原裁判产生的完整合法单副视角，不能把任意用户字节当作原生输入。

**实际推理用到的文件**如下，保持相对路径即可。仓库现有网页与服务未切换到实验策略。

- 本项目 [GD108 裁判](../../../projects/guandan/)的 cards.py、game.py。
- [V8](../v8/) 的 cards.hpp、policy.hpp、counter.hpp、value.hpp、belief.hpp。最后一个头文件是旧版静态特征代码的间接依赖，实战不会调用其中的分牌或续局函数。
- 本目录的 [ensemble.py](ensemble.py)、[policy.py](policy.py)、[build.py](build.py)、[student.cpp](student.cpp)、[features.hpp](features.hpp)、[records.hpp](records.hpp)。
- [policy.bin](../../../benchmarks/guandan/v9/policy.bin) 与 [s2/net-11.bin](../../../benchmarks/guandan/v9/s2/net-11.bin)，共 624,644 字节。前者打包自研 V8 策略与价值网络、第一组 V9 参数和五个打分系数，后者只含第二组 V9 参数。[model.json](../../../benchmarks/guandan/v9/model.json) 记录两份校验值。单独调用 Student 只运行第一组，正式配置使用 Player 取两组分数的均值。

## 一次决策如何完成

1. 按公开历史恢复当前轮次、已出牌、余牌数和最近 24 手动作的简要记录。原生代码不接收发牌种子和其他座的手牌。若当前只有一种动作或可以一手出完，直接选择。
2. 按牌型和点数取当前合法动作的代表，沿用 V8 的配牌、花色保留启发式。先计算自研策略分 `a` 和自研价值分 `q`，以 `a + 10q` 排序。按剩余总张数最多比较 5、7、8 个代表动作，并在分差允许时纳入过牌和炸弹。最终动作必须精确匹配 Python 裁判的合法动作表。
3. 每个代表动作构造 288 个静态特征。包括出完这一手后的手牌结构、同伴与对手余牌、已露出的牌、相同牌型的过牌历史、剩余大单牌和对子机会等。利用超几何分布直接计算某座持有至少若干张指定牌的机会。跨点数的机会存在相关性，组合值仅作特征。
4. 两组独立初始化的网络各自执行 288 → 160 → 96 → 48 → 3 的前向计算，隐藏层使用 SiLU。三个输出分别表示效用残差 `d`、模仿分修正 `b` 和头游方的对数几率 `h`。每组 66,499 个参数，共享原策略和价值网络共 23,158 个参数。两组均使用开发配置 7，按以下公式算分，再对两组分数取平均并选最大者。

```text
score = d + 0.01a + 1.05q + 0.08 × (b + 0.12 × (a + 10q)) + 0.60 × (2 sigmoid(h) − 1)
```

此分数只用于排序，不能解读为真实胜率。候选压缩可能漏掉更好的花色分配、配牌声明或低先验动作。无搜索版本在两人残局也不调用求解器，放弃了 V8 在部分残局的最优性证书。

## 自主训练

[teacher.cpp](teacher.cpp) 仅在离线阶段复用本项目 V8 的假设分配和续局函数。它使用自研 a1 的策略、暗牌估计和价值网络生成新的自对弈牌局。每副保留最多 96 个需要比较的局面，按剩余张数分配不同采样预算，同一局面中全部候选共用相同假设。训练常规预算为 10，早期减半、晚期加倍，仅剩两人时取唯一分配。老师的选择还看配对收益差、估计波动和先验。它是专为采样设计的低预算版本，与正式参赛的 V8 搜索强度有区别。

[记录格式](records.hpp)中每个局面只保留当前私有手牌、公开状态、候选动作以及汇总标签。每项标签来自同一局面对应动作的模拟团队净级分、头游次数与老师首选。没有使用 DanLM、DanZero 的输出、牌谱或权重训练。

| 分区 | 首个种子 | 发牌数 | 局面数 | 候选数 | 训练阶段的候选续局次数 |
|---|---:|---:|---:|---:|---:|
| train-a | 91110001 | 6,144 | 187,410 | 599,098 | 5,826,290 |
| train-b | 91130001 | 6,144 | 187,663 | 601,242 | 5,788,699 |
| valid | 91190001 | 640 | 19,685 | 62,825 | 1,108,552 |

[训练目标](train.py)以场均有符号级分加两倍头游率减一作为效用。重点最小化同一局面内各候选预测误差减去组内平均后的平方和，另加 0.24 倍绝对效用均方误差、0.28 倍老师动作交叉熵和 0.48 倍头游概率交叉熵。采用 AdamW、余弦学习率、每批 768 个局面、20 轮训练。两组随机种子共用自对弈数据，按验证总损失各自选第 11 轮。它们不代表两套独立生成的训练牌。

[验证记录](../../../benchmarks/guandan/v9/dev-validation.json)比较 8 组打分系数。两次单模型和均分组合都在配置 7 获得最高验证效用增量。相对仅用先验的局面均值增量分别为 +0.02001、+0.01977、+0.02256。均分组合在 20.12% 的验证局面改变首选。这些数字源于老师给出的候选结果，实战表现要另测。

## 复训和校验

从仓库根目录和空的 V9 训练缓存执行。本次复用已有 Python 3.12.11、NumPy 2.3.0、PyTorch 2.7.1、Apple clang 21，未新增项目依赖。训练器在目录已存在时拒绝覆盖。自对弈、训练和本地运行都不需要下载外部牌手。

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
python3.12 -B -m research.guandan.v9.generate train-a 91110001 6144 --budget 10
python3.12 -B -m research.guandan.v9.generate train-b 91130001 6144 --budget 10
python3.12 -B -m research.guandan.v9.generate valid 91190001 640 --budget 18
python3.12 -B -m research.guandan.v9.train s1 --seed 91220001
python3.12 -B -m research.guandan.v9.train s2 --seed 91220002
```

生成的原始记录和每轮参数在本机 `research/guandan/cache/v9/`。复训后可将缓存里的两份 net-11.bin 与 [s1](../../../benchmarks/guandan/v9/s1/) 和 [s2](../../../benchmarks/guandan/v9/s2/) 比对，并检查 plan.json 中的原始样本摘要。[export.py](export.py) 的 bundle 函数以 s1、配置 7 和其选中轮次重建第一份参数文件。第二份直接使用 s2 选中轮次的网络。冻结目录不可覆盖。跨平台数值库和编译参数可能造成浮点差异。
