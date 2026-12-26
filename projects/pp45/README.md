# 001　跑得快 · PP45

[弈算经](../../)　/　[选牌接口](../../engines/)　/　[对弈](../../arena/)　/　[评测](../../benchmarks/)　/　[课程](../../academy/)

采用 [PP 双人 45 张规则](reports/rules.txt)。双方各发 15 张，15 张留在局外。能管必管，对手报单后若出单张就须打手上最大的牌。先出完决定本局胜负，有效炸弹另计 10 分。不同地方规则下，策略可能改变。

[PlayLemma 第一阶段记录](../../benchmarks/stage1/)包括先手和领出权研究、三目标入口、开局试验和 100 道报单练习。新增实现保存在仓库顶层各专题目录，下面的历史玩家仍可按原命令复现。

## 先跑一局

从仓库根目录执行 `make demo ARGS="--moves"`。默认演示 V12 deep 对 V13 Specialist。也可在当前目录直接运行下面的命令。

```sh
python3 -B -m pp45.review
python3 -B -m v12.deep --build
python3 -B -m compact.review v9-A 131173008 --seat 0 --ply 1
```

第一条精算报单残局，第二条编译并自对弈，第三条复算 V9 曾经改变首选的一手牌。环境见 [根目录说明](../../README.md)。

## 研究记录

| 阶段 | 核心问题 | 对应材料 |
| --- | --- | --- |
| 一期 | 相同模型有了规则推演后如何变化？ | [数学](reports/MATH.md) · [332 局实验](reports/RESULTS.md) · [核验](reports/checks.json) · [牌谱](reports/replay.html) |
| 二期至 V9 | 怎样从小博弈和公开信息构造本地策略？ | [策略与训练](phase2_reports/TRAINING.md) · [对战表](phase2_reports/benchmarks.csv) · [V9 选例](phase2_reports/replay9.html) |
| V10 | 增大模型、使用 GPU 批处理带来多少收益？ | [实验](phase2_reports/V10.md) · [接口](v10/PLAYER.md) |
| V11 | 如何在较短时间里推断对手的暗牌？ | [实验](phase2_reports/V11.md) · [出牌](v11/PLAYER.md) · [确认赛](v11_data/confirmation/confirmation.json) |
| V12 | 不同搜索量、平均时间下表现如何？ | [实验](phase2_reports/V12.md) · [三档](v12/PLAYER.md) · [deep](v12/DEEP.md) |
| V13 | 能否针对冻结的 deep 找到获利机会？ | [实验](phase2_reports/V13.md) · [专项玩家](v13/PLAYER.md) · [结果](v13_data/verified.json) |
| League13 | 如何减少对手在残局中可以利用的弱点？ | [实验](phase2_reports/League13.md) · [追加验证](phase2_reports/League13-update.md) · [使用说明](league13/) · [对手建模](side_v13/league/REPORT.md) |

HTML 牌谱下载后可在本地浏览器离线打开。复盘可以展示双方手牌，实战推理只读取出牌者的 `View`。

## 归档说明

本目录从 PP45 各阶段交付包整理，保留上游相对路径，避免破坏权重加载和比赛协议。归档后的 [SHA-256 清单](SHA256SUMS.json) 覆盖 2,628 个导入文件。`make verify` 从仓库根目录检查清单。

- V9、V10、V11、V12 全档、V13 和 League13 的离线玩家所需源码和权重均保留。早期说明见 [一期](PHASE1.md) 和 [二期](PHASE2.md)。历史报告中的推荐以各自当时的实验为准。
- 保留已脱敏的模拟局面与答复，用独立匿名编号替换 556 个会话标识。计时材料的个人目录改为相对路径或解释器名称，并同步更新引用这些文件的摘要。原始出牌、结算和测量值不变。
- 省略第三方对手权重、编译缓存、远程调度、个人工作区配置以及部分早期中间训练产物。V10 本地流水线保留原有的结果写入函数，解除对远程模块的依赖。供核验使用的三份训练日志已纳入清单。
- 历史报告描述的是完整实验环境，部分重训、远程调用、打包与第三方对手实时重赛需要额外材料。当前支持的离线流程见 [评测说明](../../benchmarks/)。历史脚本中的 `--run` 或 `--live` 可能触发外部请求或重写数据，日常复盘无需使用。
