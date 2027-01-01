# 掼蛋 V10 · 三家应牌与团队收益

[单副实战入口](policy.py) · [验收与复盘](../../../benchmarks/guandan/v10/README.md) · [V9 基线](../v9/README.md)

V10 在自研 V9 的候选动作上学习两个问题。出这手牌后，其他三家各自有没有能力压住它？如果换一种出法，本队拿头游的机会和净级分会怎样变？训练时可以用自对弈裁判的完整牌局生成标签，实战时只传行动者的观察。所有新增数据、权重均来自本项目，DanLM 和 DanZero 的权重、动作与牌谱均未进入训练。

## 运行

在仓库根目录执行。需要 Python 3.12 和支持 C++20 的 clang++。首次调用会在 `research/guandan/cache/v10/` 按源码摘要编译动态库。实战不需要 PyTorch、NumPy 或任何外部牌手。

```python
from projects.guandan.game import deal
from research.guandan.v10.policy import Player

player = Player()
state = deal(101650001, 7)
obs = state.observe()
decision = player.inspect(obs)
assert decision["choice"] == player(obs)
for row in decision["candidates"]:
    print(row["index"], row["label"], row["margin"])
while state.turn is not None:
    state = state.play(player(state.observe()))
print(state.order, state.scores)
```

`player(obs)` 返回原 Python 裁判的合法动作下标。只支持 GD108-v1 独立单副。遇到进贡、抗贡会拒绝，因为这些额外公开信息尚未建模。此版本走独立研究入口，未变更网页服务默认策略。

运行所需的文件见 [runtime_files](../../../benchmarks/guandan/v10/test_player.py)。除了本目录的实战代码、V8 和 V9 部分头文件与 V9 前向代码，还需要以下五份文件。

- [V9 主参数](../../../benchmarks/guandan/v9/policy.bin)和[第二网络](../../../benchmarks/guandan/v9/s2/net-11.bin)，共 624,644 字节。
- [V10 第一网络](../../../benchmarks/guandan/v10/one/network.bin)和[第二网络](../../../benchmarks/guandan/v10/two/network.bin)，各 350,552 字节。
- [打分配置](../../../benchmarks/guandan/v10/settings.json)。四份二进制参数总计 1,325,748 字节。

### 如何读一次决策

`inspect()` 给出最终下标和进入评分的各个候选。用 `obs.moves[row["index"]].cards` 可得到实际出牌。`baseline` 是 V9 先验分，`margin` 是相对先验首选的调整后分差，零对应先验首选，正数越大越优。只有一个候选时 `forecast` 为 `None`。其余情况给出双网络平均的下列分布。

| 字段 | 各分量的含义 |
|---|---|
| regular | 三家能否用同牌型的普通牌压住目标 |
| bomb | 三家能否用炸弹、同花顺或四王炸压住目标 |
| finish | 三家能否用一手合法应牌直接走完 |
| initiative | 下次有人走完或新一轮领出，先发生的事件属于哪一座 |
| first | 本副头游属于哪一座，包括已经产生的头游 |
| levels | 本队净级分，顺序为 −3、−2、−1、+1、+2、+3 |

前三项每项都是 8 个互斥组合的概率。位值 1、2、4 分别代表下家、对家、上家。例如 `regular[2]` 表示只有队友具备普通跟牌能力，`sum(regular[i] for i in (2,3,6,7))` 表示队友具备这种能力。过牌时以当前桌面目标为参照。能力是把每家单独拿来比较的静态条件，不能据此断言他们会轮到、会选择压牌或都能在同一轮出牌。后两组座位分布按自己、下家、队友、上家排序。

这些分类器学习了同一种能力在三家之间的相关性。不同能力分开预测，没有构造覆盖所有手牌或所有事件的联合后验，也没有强制所有输出满足牌数约束。例如剩一张的队友在真实规则下不可能出炸弹，模型仍可能分配极小非零概率。教学或裁判需要的确定性结论应先由规则验证。

## 从观察到出牌

1. [共享先验](shared.hpp)只对当前手牌生成动作，复用 [V9 前向](../v9/student.cpp)的候选和特征。全场余牌超过 70 张、43 至 70 张、其余阶段各最多取 5、7、8 个代表，按牌型、点数、张数和带对点数合并。只剩一个动作或可直接走完时提前返回。第二个 V9 网络复用同一批特征，从归一化项还原基础分，浮点舍入可能影响极接近的平分。正式对手始终调用原版 [V9 双网络](../v9/ensemble.py)。
2. [432 维编码](encode.hpp)保留 V9 的 288 维并增加 144 维。新增信息包括先验分差、余牌孤张和可组合性、所有未见牌合起来能形成的牌型上界、三家余张和近 24 步公开过牌与抢牌记录。不会把未见牌分配给某个座位。座位、余张、全程出牌统计由公开历史恢复。
3. 每套网络的共享层为 432 → 144 → 96，激活用 SiLU。28 个输出分四组归一化，分别对应三类三家应牌组合和下一次控制权。将这 28 个概率与共享的 96 维拼接，再经 124 → 64 → 10 预测净级分和头游座位。每套 87,638 个可训练参数。[C++ 实战代码](player.cpp)只做确定性前向，不采样暗牌、不展开后续对局，也不调用残局求解器。
4. 令 `S` 为 V9 先验分，`b` 为其首选。模型 j 从头游座位算出本队与对方概率差 `Hj`，从净级分正负算出同一事件的概率差 `Wj`。两者同权。配置 team 的头游奖励系数为 2，打分如下。

```text
Uj(a) = E_j[净级分 | a] + 2 × (Hj(a) + Wj(a)) / 2
dj(a) = Uj(a) − Uj(b)
margin(b) = 0
margin(a ≠ b) = (d1(a)+d2(a)) / 2 + 0.55 × (S(a)−S(b))
                − 0.12 × |d1(a)−d2(a)| − 0.01
```

分歧惩罚针对两个模型对改选收益的分歧。如果没有正分差就沿用先验。分差没有胜率单位，也不是最优性证明。候选压缩可能丢失更好的花色选择、配牌声明或低先验出法。

## 自对弈与训练

[采样器](collect.cpp)在发牌前等概率选择 8 种配置。4 种全员采用冻结先验；其余分别为先验对主动抢牌、先验对保炸让队友、先验对 V8 快速策略，以及四种风格同桌。主动和保守牌手都在 V9 分数上作固定调整。角色按座位随机轮转。V8 快速策略参与续局，其动作不作训练根节点。

每副至多保留前 48 个有多种候选的局面。原出法和另一个按带温度的先验随机抽取的出法，在相同发牌和相同座位策略下分别沿原牌局或替换分支打到级分确定。自对弈时每个牌手也只看自己和公开历史。[记录](sample.hpp)保存个人观察、候选编号、策略组和结果标签，排除另三家手牌、发牌种子。静态跟牌标签由自研原生代表动作生成器产生，收益标签来自实际分支。[训练输入](extract.cpp)仅从观察和候选计算，策略组编号只作审计。没有为每种选择穷举暗牌或对手反应。

| 分区 | 发牌起点 | 副数 | 成对局面 | 变更头游队 | 变更下一控制座 | 生成耗时 |
|---|---:|---:|---:|---:|---:|---:|
| part1 | 101100001 | 10,240 | 357,996 | 48,280 | 172,042 | 463.01 秒 |
| part2 | 101200001 | 10,240 | 357,999 | 48,861 | 171,236 | 465.42 秒 |
| valid | 101300001 | 1,280 | 44,489 | 6,006 | 21,420 | 57.36 秒 |
| diagnostic，四种风格同桌 | 101600001 | 1,040 | 29,864 | 4,166 | 13,752 | 30.46 秒 |

两份训练数据共 715,995 对、1,431,990 个动作标签。其中 293,760 对改变最终净级分，97,141 对改变头游队。不同行可能来自同一副，行数不能当独立牌局数。

[训练器](train.py)使用成对效用误差与多任务交叉熵。令 `g` 为该行动者所在队的净级分。训练效用 `u = g + sign(g)`，预测值为净级分分布在此效用上的期望。成对项 MSE 计算同局两动作的预测效用差与真实效用差之间的均方误差。

```text
选轮损失 = CE(净级分) + 0.26 × MSE + 0.30 × CE(头游座位)
训练损失 = 选轮损失 + 0.38 × CE(下一控制座)
          + 0.15 × (CE(普通跟牌组合) + CE(炸牌组合) + CE(直接出完组合))
```

两个初始化各用自己独立的训练发牌，共用验证集和 V9 先验。按整对打乱，批大小 1,024，AdamW 初始学习率 0.003，经余弦退火至 0.00022，权重衰减 0.008，梯度范数上限 2。每套各训练 16 轮，按验证选轮损失最小选中第 7、6 轮。两个完整训练过程分别耗时 88.05 和 79.62 秒，包括构建输入缓存。开发赛另选实战头游权重，详见[验收说明](../../../benchmarks/guandan/v10/README.md)。

- 第一套训练的[输入和来源](../../../benchmarks/guandan/v10/one/plan.json)、[完整日志](../../../benchmarks/guandan/v10/one/log.jsonl)、[选轮](../../../benchmarks/guandan/v10/one/selected.json)。
- 第二套训练的[输入和来源](../../../benchmarks/guandan/v10/two/plan.json)、[完整日志](../../../benchmarks/guandan/v10/two/log.jsonl)、[选轮](../../../benchmarks/guandan/v10/two/selected.json)。

## 复训

在仓库根目录、空的 V10 缓存中执行以下命令。训练环境为 Python 3.12.11、NumPy 2.3.0、PyTorch 2.7.1、Apple clang 21。实战源码摘要决定动态库文件名。浮点、原生指令集或工具链变化可能使复训结果不同。

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
python3.12 -B -m research.guandan.v10.generate part1 101100001 10240
python3.12 -B -m research.guandan.v10.generate part2 101200001 10240
python3.12 -B -m research.guandan.v10.generate valid 101300001 1280
python3.12 -B -m research.guandan.v10.train one part1 101400001
python3.12 -B -m research.guandan.v10.train two part2 101400002
python3.12 -B -m research.guandan.v10.generate diagnostic 101600001 1040 --suite 7
python3.12 -B -m benchmarks.guandan.v10.diagnose
```

采样与训练拒绝覆盖已有目录。新权重写入 `research/guandan/cache/v10/{one,two}/network.bin`，可与验收目录对应文件做摘要比较。诊断命令使用验收目录的已冻结权重和本地诊断样本，复核 [forecast.json](../../../benchmarks/guandan/v10/forecast.json)。正式对局、推理与重放不需要保留原始训练样本。
