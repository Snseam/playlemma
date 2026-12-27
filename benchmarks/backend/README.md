# 三款游戏的计算后端替换实验

跟踪 [#2](https://github.com/Snseam/playlemma/issues/2)。基线为 [6e6d35d](https://github.com/Snseam/playlemma/tree/6e6d35d3b4fe8e2bffb4c35e2e23ca39899d9b96)。保留比赛协议锁定的引擎和裁判文件。候选只在单线程、独立的离线进程中执行。退出进程即恢复。生产服务没有导入这个目录。不得把这里临时替换模块函数的测试方法装进服务。

## 判断

2026-12-28，在 Apple M1 Pro 上使用 CPython 3.12.12。每次使用相同合法视图、原动作次序、原模型与原搜索预算。暂列 128 个具名策略配置，跑得快 58、掼蛋 37、斗地主 33。21 个配置实际进入替换路径，1 个执行了对照但未调用后端，106 个未测。9 个服务档位和跑得快竞技场的 13 个入口有重叠。没有策略切换默认实现。

| 覆盖 | 已经验证 | 决策 |
| --- | --- | --- |
| DDZ54 V4、标准 V4.1 | 只替换 65 维输入、32 隐单元的浮点评分。各 2,193 步，分别核对 15,719 和 15,717 个原始分数，逐位一致。两版动作与后继状态均一致 | 通过局部试用，保留原实现供回退 |
| 跑得快净分、胜率、综合 | 16 副固定开局，每副 576 个等权世界。三目标 48 份报告、390 个动作估值及并列集一致。另用 544 世界的非等权后验确认旁路 | 复用布局后归约耗时为原实现的 0.868 倍，含续打仍为 1.013 倍。保留原实现 |
| 跑得快 V11、V12、Specialist 和联盟 | 10 个竞技场入口各 4 副，9 个命中共享的等权整数求和。仅在原实现读取原生续打整数行时替换。原有浮点加权、策略路由和次级排序保持原样 | 只核验命中的局部计算。pure 没有归约，单列为未替换。共享热缓存和观测开销不支持速度结论 |
| 掼蛋 V4 的净分、头游 | 3 副牌两种目标共检查 494 个决策。63 个采样局面，155 个候选均值和 15 个并列案例一致。每路径复测 6 轮 | 总用时相对原实现分别为 0.950 和 1.101 倍，未见稳定收益。保留原实现 |
| 掼蛋 V1/V2、斗地主 V1/V2/V2-pass | 每配置 8 副，各自复核完整轨迹。仅用一个世界替换整数分数的最终选优，原启发式和搜索照常计算 | 两种布局的 5 个配置均退化，保留原实现 |

[原始报告](results/)提供分组、逐次计时及库摘要。两个独立运行的候选布局各有自己的基线，环境噪声和缓存可能影响比例。首轮只在同机同版本下评估。不将局部归约、等价自对弈或相同轨迹视作棋力提升。

## 如何复核

在仓库根目录运行。下列命令无需 Chalkstub、外部权重或网络。第一条运行独立单测。第二条盘点本机资产和注册表，单独输出未归属资源、动态策略与第三方依赖。第三条按唯一策略 ID 汇总已有报告。第四条在两侧都使用原 Python 评分，结果标为 control。

```sh
PYTHONPATH=projects/pp45 python3 -B -S -m unittest discover -s benchmarks/backend -t .
python3 -B -m benchmarks.backend.inventory
python3 -B -m benchmarks.backend.coverage
python3 -B -m benchmarks.backend.doudizhu --control
```

重跑原生测量需另备可信的本地 Chalkstub 开发包与相应动态库。设置 CHALKSTUB_ROOT、DENSE_LIB、CPU_LIB，分别指向 Python 包的父目录、严格浮点库和整数 CPU 库。不要从远端自动加载二进制。跑得快另需仓库指定的 NumPy 和本机构建，历史竞技场还需要配套归档。缺少权重时单列缺口，不用另一个模型顶替。

```sh
export PYTHONPATH="$CHALKSTUB_ROOT:$PWD/projects/pp45"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B -m benchmarks.backend.doudizhu --library "$DENSE_LIB" --version v4.1 --first 92001001
python3 -B -m benchmarks.backend.ranking --library "$CPU_LIB"
python3 -B -m benchmarks.backend.guandan --library "$CPU_LIB"
make build PYTHON=python3
python3 -B -m benchmarks.backend.pp45 --library "$CPU_LIB"
python3 -B -m benchmarks.backend.arena --library "$CPU_LIB"
```

- 斗地主对 v4 和 v4.1 分别运行三个起始种子 92001001、92002001、92003001。每批 16 副，前两批逐副交替执行次序，第三批逐副交换地主和农民队。每步两侧独立调用策略并推进状态，逐位检查奖励调整前的网络输出。候选初始化、编码、推理、搜索和状态推进在计时内，重算和日志在计时外。原始分数错误、回退或不合法的动作都会中止验证。原生门槛为每批至少节约 10% 总用时，单步 P99 增幅不超过 10%，180 秒以内且联合峰值常驻内存不超过 512 MiB。第三批两版均无流局，同牌换队后胜局积分 0.5、净分 0，这是逐步一致产生的对称结果。样本无差异不能给出总体强度的非劣证明。
- ranking、guandan 和 pp45 各加一次 `--uniform`，与逐批打包对照。只对引擎提供的等权整数行复用固定布局，不将后验概率取整。ranking 核对最终选择，用途是识别不值得迁移的小操作。guandan 和 pp45 计时范围见报告 scope，性能退化标为 hold 并以 1 退出，diagnostic 仍需更多证据。运行错误或缺资产不能计为通过。
- 资产文件不是策略数量。未测试项继续按模型归属、规则、预算和可用权重核验。对近似或改变策略的路径需另行冻结对手、牌组、非劣界及多重比较协议，按副报告胜率和净分差的区间。第三方权重不随本实验发布。
