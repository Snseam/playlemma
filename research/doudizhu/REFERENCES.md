# 斗地主公开资料与复现边界

2026 年 12 月 27 日补充了三个公开模型的实战验证。可查阅 [V7 联赛与复核方法](../../benchmarks/doudizhu/V7.md)及 [V4 至 V6 的复现记录](../../benchmarks/doudizhu/OPEN.md)。

## 已在本机接入的对手

| 资料与版本 | 本地处理 | 能支持的结论 |
| --- | --- | --- |
| [RLCard RuleAgent V1](https://github.com/datamllab/rlcard/blob/d7d0a957baf4cc7225a50522adb0164bf130a9d0/rlcard/models/doudizhu_rule_models.py) | [适配代码与 MIT 声明](../../benchmarks/doudizhu/rlcard_v1.py)保留上游拆牌与跟牌规则。以 DDZ54 的牌型、长度、主点代替原表对应列，并隔离随机数。 | 比较对象是适配版。当地规则允许双王同时作单翼等，和原动作表有差异。 |
| [DouZero，ICML 2021](https://arxiv.org/abs/2106.06135) · [Kwai 代码](https://github.com/kwai/DouZero/tree/718a5c920bf3361e34178a38f3b80458e176b351) | [WP、ADP 权重镜像](https://huggingface.co/palemoky/douzero-baselines/tree/57b3914046c2a0877016b8b8830fd07cf5b0ba08)各取地主、下家、上家三个模型。ADP 三份摘要还与 PerfectDou 仓库附带的 DouZero 对手一致。按候选动作编码，保留最近 15 步，使用 [NumPy 推理](../../benchmarks/doudizhu/douzero.py)。 | WP 以胜负为目标，ADP 以分数为目标。两者均用于 V4 教师示范和实战。V5 组合二者，V6 复用 WP 提名动作。 |
| [AlphaDou 仓库中的 DouZero ResNet 对手](https://github.com/RuBP17/AlphaDou/tree/13e740c08c3b653c2bef6ca345fc8fa6adc7d362/baseline/best) | [仓库说明](https://github.com/RuBP17/AlphaDou/blob/13e740c08c3b653c2bef6ca345fc8fa6adc7d362/README.md)将 best 列为 DouZero ResNet。按三席分别读取权重，使用 [NumPy 实现](../../benchmarks/doudizhu/residual.py)的卷积与残差层，保留最多 32 步历史。 | 独立打满所有候选作对手，在 V6 中只对入围动作重排。对手名为 DouZero ResNet，未跑 AlphaDou 论文的叫分与出牌联合模型。 |

对手与候选只收到行动者的手牌、公开底牌、历史、余牌张数、角色和合法动作。未见牌池从整副牌减去公开出牌与本座手牌得到。各模型按上游格式取用所需的部分字段。上游编码中即使有未被用于输出的全手牌字段，核对时也只传空列表。叫分不混入出牌历史。裁判产生合法动作，网络不能自行改变牌型或提交非法动作。

第三方权重、ONNX 与外部参考源码仅存入忽略目录。校验摘要见 [DouZero 清单](../../benchmarks/doudizhu/douzero_files.json)和 [ResNet 常量](../../benchmarks/doudizhu/residual.py)。本地推理从已核对的 ZIP 读浮点数组，必要时用 `pickletools.genops` 检查元数据，不反序列化执行模型。网页只加载项目的蒸馏参数。第三方资料及其使用、再分发条件仍以各自上游声明为准。

## 三项独立核对

1. [输入一致性](../../benchmarks/doudizhu/verify_features.py)用 480001 至 480008，对比两份已锁定摘要、经核对的上游编码函数。232 个公开局面、1,747 个合法动作，两套输出逐元素相同。只载入列出的数值函数。
2. [WP、ADP 对 ONNX](../../benchmarks/doudizhu/network_check.json)在 232 个局面各算两套网络，464 次比较、3,494 个动作值，首选差异 0 次，最大绝对误差约 0.000214。检查环境为本机已有的 ONNX Runtime 1.23.2、NumPy 2.2.6。
3. [ResNet 对 PyTorch](../../benchmarks/doudizhu/residual_check.json)在 68000001 至 68000004 的 91 个局面、909 个动作上，用 PyTorch 1.12.1 原生卷积和归一化算子独立计算，首选差异 0 次，最大绝对误差约 3.03 × 10⁻⁷。未用 `torch.load`。

以上验证限于所列输入与权重。第二、三项是独立环境下的附加核对。网页和 V4 至 V6 的比赛都无需安装这两个框架。已有相应环境可执行以下命令。

```sh
python -B -m benchmarks.doudizhu.weights --onnx
python -B -m benchmarks.doudizhu.network_check
python -B -m benchmarks.doudizhu.residual
python -B -m benchmarks.doudizhu.residual_check
```

## V7 实际使用的模型和论文

- [PerfectDou，NeurIPS 2022](https://arxiv.org/abs/2203.16406)与[官方实现](https://github.com/Netease-Games-AI-Lab-Guangzhou/PerfectDou/tree/594404922ee3810e2d84b80bb2c2846cb20e5390)在训练时使用全局信息，部署时只保留局部观测。现在已使用原版 Python 3.7 编解码器、动作表和三个 ONNX 模型参加换边赛。[九个文件比对](../../benchmarks/doudizhu/v7_evidence/perfectdou_validation.json)均吻合官方 Git 对象。
- [FPDou，2026-12-23](https://arxiv.org/abs/2612.39450)用广义弱化虚拟博弈处理学习中的对手变化，把两农民在训练中视为一方，并用正则项缩小联合训练与分开执行之间的差别。论文讨论了近似和局限。[第三方接入脚本](https://github.com/AtaraxosAI/doudizhu/blob/acdcf199cf422e2b683cb22142b8e7cb33b14460/scripts/install-fpdou.sh)给出了公开权重包的下载地址。已按原始检查点复现 [FPDou 公开决策网络](../../benchmarks/doudizhu/fpdou.py)，两个目标均在 [PyTorch 校验](../../benchmarks/doudizhu/v7_evidence/fpdou_validation.json)中逐局面对照，并分别进入独立比赛。
- [HyperDou](https://github.com/ysyms/HyperDou/tree/3fb4eb91e401f375e9550fdd7de6428371aa7f7e)与[开放权重页](https://huggingface.co/ysyms/HyperDou)区分直接推理、附加搜索及不同优化目标，强调隐藏信息隔离与同牌换边。V7 采用前者的 v1.0 BF16 权重。[NumPy 实现](../../benchmarks/doudizhu/hyper.py)与原版 Rust 和 PyTorch 的决策经过两类牌谱交叉验证。其排行榜与 HyperDou-Max 的成绩仍属作者报告。

## 论文启发与未覆盖的模型

- [AlphaDou，2024](https://arxiv.org/abs/2407.10279)把叫分纳入训练，联合估计胜负与得分，并用一类估计筛选、另一类排序。V5、V6 采用了分开评估胜负和分数的思路。V6 筛选与打分的顺序、权重及其 V2 叫分均为本地选择。

本地赛果只采用相应版本实际留存的逐局记录。[残局求解](README.md)另给出按固定假设可验证的局部最优性。
