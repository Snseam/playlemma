# 二期复核与重训

[主要结论](RESULTS.md) · [完整对战表](benchmarks.csv) · [本地选牌](../compact/PLAYER.md) · [训练设计](TRAINING.md)

在本包根目录运行。原实验为 Apple Silicon、Python 3.14.7、Apple clang 21。训练与 NumPy 前向校验使用 Python 3.12 和 NumPy 2.3.5，训练时 VECLIB_MAXIMUM_THREADS=1。统计用到 Python 3.12 起提供的 Random.binomialvariate。精确逐文件复核建议使用匹配的 Python 版本。游戏裁判、一期提示和 V2 估分在 pp45 目录。第三方检查点和编译缓存没有打包。

## 1. 本地运行和复盘

打开 [replay9.html](replay9.html) 即可离线逐手查看 96 局选例，顶部汇总是两批各 28,000 局。双方明牌只供复盘。旧版 [V7 页面](replay.html) 另行保留。希望用代码复算其中任何一步时运行以下命令。

```sh
python3 -B -m compact.standalone --build --play
python3 -B -m compact.review v9-A 131173008 --seat 0 --ply 1
python3 -B -m compact.review v9-B 132497001 --seat 1
```

第一手示例的公开手牌为 44777889JJQQKK2。网络首选对 4，在 34 组共同暗牌中对 4 预计 +6.97、对 8 预计 +8.59，综合分改选对 8。这个概率来自有限模拟。命令中的座位 0 或 1 指我方坐哪一边。CLI 也可读取 v9-v2max、v9-runfast、v9-k48。只加载本地 V9，其他策略动作从归档读取。缺少某项数据表示该动作没有进入计算。再次生成页面用 `python3 -B -m compact.publish`。

## 2. 不联网复核

```sh
shasum -a 256 -c SHA256SUMS
python3 -B -m compact.evidence
python3 -B -m compact.lock9
python3 -B -m compact.live9 --fast
python3 -B -m compact.final
python3 -B -m runfast.verify
python3 -B -m challenge.audit
python3 -B -m challenge.pure
python3 -B -m phase2.verify_runs
```

在刚解压时核对清单。compact.evidence 从计时原始行重算各层统计，从主赛归档重算整副均值、标准误和附加区间，并比对表格。compact.lock9 复核版本依赖和七组机器赛的完整合法性、胜负、净分、整副自助法统计和结果摘要。compact.final 复核 V8。加上参数 `--rerun 5` 会额外重算双方选牌，需要先准备两套对手。compact.live9 默认不调用远端模型，去掉 `--fast` 后会用本地 V9 和一期估分重算全部选择或提示并核对存档，需先完成本地编译。带 `--run` 的 live 模块才允许请求 Codex。runfast.verify 复核原始两组映射、动作和结算，`--recompute 3` 需外部权重。训练历史与核验数据可按 [V7](../challenge_data/verified.json)、[早期二期](verification.md)、[小博弈](smallgame.md)、[公开残局](public.md) 阅读。

本地模型编译后可用以下命令重算短残局与开发诊断。

```sh
python3 -B -m compact.endings
python3 -B -m compact.openings
```

前者重算原有 256 题和八个子局的结果，后者读取归档的 2,400 副第一手干预结果重算区间。两者均独立于 56,000 局主赛。完整 V9 七组主副赛的种子、候选设置、对手使用方式见 [lock9.py](../compact/lock9.py) 和[冻结清单](../compact_data/confirmation9-plan.json)。对手构建后，另可在新目录运行：

```sh
python3 -B -m compact.contest new-development --run --start 171000001 --deals 1500 --workers 6 --params '{"worlds":34,"top":3,"prior":6,"bonus":1,"cut":0.21}'
python3 -B -m compact.contest new-development --rerun 3
```

再次运行使用相同归档会续写缺少的牌副或复核已完成的日志。同一批牌不作为新证据。以上是示例开发赛，正式新赛需要另定未用过的批次、计时语料和验收条件。

## 3. 仅需复算外部策略或训练时

以下构建命令会从固定上游版本下载缺失的模型和校验源码。用能导入 NumPy 的 Python 执行。实际比赛只用两个对手的已核验本地缓存。权重原文仅保存在各自 cache 目录，完整包未附带这些目录。

```sh
export VECLIB_MAXIMUM_THREADS=1
python3 -B -m challenge.build --benchmark
python3 -B -m compact.standalone --build
python3 -B -m compact.accelerate
python3 -B -m runfast.build --fetch --source
python3 -B -m compact.preflight
python3 -B -m compact.coverage
python3 -B -m compact.lock9 --rerun 5
python3 -B -m runfast.verify --recompute 3
```

上游权重只作为冻结对手和早期蒸馏信号。下载与哈希见 [Kuapao](../challenge/model.py) 和 [RunFast](../runfast/checkpoint.py)。V9 选牌入口位于 [standalone.py](../compact/standalone.py)，比赛入口位于 [lock9.py](../compact/lock9.py)，实际选牌共用 [quick.py](../compact/quick.py)。第一手和续打都只用我方模型。预检会更新本地预检摘要，跨平台复现建议先将归档复制到独立工作目录。

```sh
for suite in tests phase2_tests challenge_tests compute_tests runfast_tests compact_tests
do
    python3 -B -m unittest discover -s "$suite" -q || exit 1
done
```

本轮依次通过 41、34、15、6、8、11 项。RunFast 的源码对齐测试需要固定版本参考源码。新机器的二进制摘要、CPU 时间和浮点尾数可能不同。复算牌谱时不要求重编译出的二进制逐字节一致。新建原协议的正式比赛时严格检查二进制绑定。

## 4. 重新训练

仅在独立副本中执行，训练会写同名参数和曲线文件。前两种小网络实验另用 `python3 -B -m phase2.train --deals 4500 --epochs 16`。大网络与轻量网络按下列步骤训练。

```sh
export VECLIB_MAXIMUM_THREADS=1
python3 -B -m challenge.build --data
python3 -B -m challenge.fit --epochs 8 --shards 5
python3 -B -m challenge.improve --deals 18000 --worlds 32 --top 7
python3 -B -m challenge.refine
python3 -B -m compact.generate --deals 24000 --workers 5
python3 -B -m compact.train
python3 -B -m compact.light --epochs 8 --shards 5
python3 -B -m compact.small
```

训练中间文件可重新生成。完整包保留每轮权重、曲线、训练种子、分组和验证数据摘要。已选模型为 compact_data/v8-6.bin 及 compact_data/small-5.bin。历史快照为 challenge_data/student-5.bin、student-8.bin、v6-4.bin。旧版二期的网络参数和训练评估位于 phase2_data。运行内置复核前请勿用新参数覆盖旧权重。新训练的模型须另存并另立新赛计划。

计时复算可使用 `python3 -B -m compute.timing measure --split calibration --tag local-check --policy K8=compute.timing:k8 --policy K8fast=compact.speed:optimized --policy V9=compact.lock9:choose`。只能使用未占用的标签。原始 V9 计时计划、实战分布补测、缓存与精度限制见[用时报告](TIMING.md)。重新测量应使用新的输出，保留原始结果。
