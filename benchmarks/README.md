# Benchmarks · PP45 评测

按整副牌配对统计。每副牌固定起始座位，将两名玩家互换位置。胜率按先出完计算，净分包含有效炸弹和全关等规则的结算。两项都要看。

| 记录 | 规模 | 可以得出的结论 |
| --- | ---: | --- |
| [V11 确认赛](../projects/pp45/phase2_reports/V11.md) | 112,000 局 | 保留为低延迟档。对手是冻结的 V9 和 K8。 |
| [V12 三档主赛](../projects/pp45/phase2_reports/V12.md) | 262,144 局 | 纯网通过，限定搜索量和共同平均耗时两档未能稳定战胜两个基线。 |
| [V12 deep 附加检验](../projects/pp45/v12_data/paired-k48/summary.json) | 12,288 局 | 对完整 K48 胜率 52.14%，场均净分 +0.204。这里按平均耗时匹配，搜索量不同。 |
| [V13 Specialist](../projects/pp45/phase2_reports/V13.md) | 16,384 局 | 其中对 deep 的 8,192 局，胜率 50.049%，95% 区间覆盖 50%，场均净分 +0.01257。没有限制双方耗时相同。 |
| [League13 和 Adaptive](../projects/pp45/phase2_reports/League13.md) | 16,384 局 | League 对 Specialist 胜率 49.76%。在 48 个未见的小残局里，safe 的局部可利用度更低。 |
| [手牌推断补充实验](../projects/pp45/phase2_reports/League13-update.md) | 22,528 局开发赛 | 14,336 局和 8,192 局两组去重计算。没有足够证据替换原模型。 |

**当前选用 V12 deep 作为通用基线。** 这组实验能比较指定规则和对手下的表现，无法证明全局最优。开发赛不计入正式赛。各版本测试对手不同，不把表中胜率排成统一排行榜。

## 复核

在仓库根目录运行。Python 3.12 和 NumPy 环境见 [安装说明](../README.md)。

| 命令 | 检查内容 |
| --- | --- |
| `make verify` | 对照脱敏归档清单核验 2,628 个文件，只读。 |
| `make test` | 一期规则与推演测试，332 局存档快速重放，换座与非法动作测试。 |
| `make audit` | 编译并复算 V11 和 V12 的归档比赛，检查 V13、League13 和后续实验的协议、牌谱、统计及抽样决策。 |

`make audit` 会按原验证程序重新写出少量 V13 和 League13 结果 JSON，最后复查归档摘要。若在其他硬件或数值环境运行，请先保留独立工作副本，检查任何差异。完整重训、第三方对手实时出牌和原机耗时复测均未包含在此命令内。

历史复核可在 `projects/pp45` 下使用 `python3 -B -m compact.lock9`、`python3 -B -m compact.evidence` 或 `python3 -B -m compact.final`。校验通过只说明证据与结论一致，未达晋级门槛的实验也会通过校验。
