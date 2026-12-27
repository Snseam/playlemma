# 三款游戏的计算后端替换实验

跟踪 [#2](https://github.com/Snseam/playlemma/issues/2)。基线为 [6e6d35d](https://github.com/Snseam/playlemma/tree/6e6d35d3b4fe8e2bffb4c35e2e23ca39899d9b96)。保留比赛协议锁定的引擎和裁判文件。候选只在单线程、独立的离线进程中执行。退出进程即恢复。生产服务没有导入这个目录。不得把这里临时替换模块函数的测试方法装进服务。

## 判断

2026-12-28，在 Apple M1 Pro 上使用 CPython 3.12.12，第三至第五轮为 3.12.11。每次使用相同合法视图、原动作次序、原模型与原搜索预算。暂列 135 个具名策略配置。103 个配置实际使用了候选计算，19 个执行了对照但没有命中，13 个未测。只有 4 个达到本机局部试用条件。9 个服务档位和跑得快竞技场的 13 个入口有重叠。没有策略切换默认实现。

| 游戏 | 具名配置 | 命中局部替换 | 已跑未命中 | 未测 |
| --- | ---: | ---: | ---: | ---: |
| 跑得快 | 65 | 46 | 13 | 6 |
| 掼蛋 | 37 | 25 | 6 | 6 |
| 斗地主 | 33 | 32 | 0 | 1 |

首轮为 128 个配置。第二轮依据 [screen.py](../../projects/pp45/v12/screen.py) 和 [dev.py](../../projects/pp45/v12/dev.py) 新增四个 fit1 纯网络与 r0/e5 的三档策略，重复对手不重复计数。39 个静态注册来源已映射。V14 的五份成员摘要来自清单锁定的发布包，第二轮的独立评测目录内 56 项所需资产均已校验。38 个配置另有外部依赖。仍有 110 项清单文件未归属，包含副本、规则变体与开发资源。动态构造、规则变体与第三方权重待单独确认。

| 覆盖 | 已经验证 | 决策 |
| --- | --- | --- |
| DDZ54 V4、标准 V4.1 | 只替换 65 维输入、32 隐单元的浮点评分。各 2,193 步，分别核对 15,719 和 15,717 个原始分数，逐位一致。两版动作与后继状态均一致 | 通过局部试用，保留原实现供回退 |
| 跑得快 Phase 2 的 net1、net2 | 两个独立批次各 16 副，逐配置换进程对照。合计 1,004 步、8,759 个未居中的分数逐位一致，动作和后继完全相同 | 通过本机局部试用。两版分别使用原耗时的 41.7% 至 45.7%、56.2% 至 58.0% |
| 其他 Phase 2 分支 | 包含 net1、net2 的十个配置各两副诊断牌。核对 157,599 个网络分数和行为模型分数。posterior 的 19 次未参与决策的网络调用单列 | 共九个配置命中。v4plain 没有实际命中 |
| 跑得快历史配置 | V11 至 V14 及三种开局策略共 21 个配置，每个 4 副，13 个使用共享整数归约，144 批、1,294 个求和结果一致 | 只覆盖实际执行的求和，可能只发生在共用的后续策略内。8 个未命中 |
| 跑得快 V8 四档 | 222 步中，8、16、20 个世界三档共核对 692 个均值、10,032 个整数单元，逐位一致。0 世界仅走原网络 | 保留原实现，需独立进程计时 |
| 掼蛋 V7 六个配置 | 4 副诊断牌共 2,347 步、491 次树评分。另用两批独立牌复测 9,186 步、1,635 次评分，逐位一致 | 两批均未达到总用时门槛，保留原实现 |
| 掼蛋 V3、V3safe 和斗地主 V3 | 各八副，446 个线性打分逐位一致。掼蛋保留原残局修正，斗地主仅替换叫分中的点积 | 单行跨语言调用未证明有稳定收益 |
| 掼蛋 V1/V2 头游、V2safe 和斗地主 V0、guard | 各八副，对照整数选优。斗地主两项仅在叫分时选优 | 保留原实现 |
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
python3 -B -m benchmarks.backend.ranking --library "$CPU_LIB" --additional --uniform
python3 -B -m benchmarks.backend.linear --library "$DENSE_LIB"
python3 -B -m benchmarks.backend.phase2 --library "$DENSE_LIB"
python3 -B -m benchmarks.backend.value_trial --library "$DENSE_LIB"
python3 -B -m benchmarks.backend.history --library "$CPU_LIB"
```

- 斗地主对 v4 和 v4.1 分别运行三个起始种子 92001001、92002001、92003001。每批 16 副，前两批逐副交替执行次序，第三批逐副交换地主和农民队。每步两侧独立调用策略并推进状态，逐位检查奖励调整前的网络输出。候选初始化、编码、推理、搜索和状态推进在计时内，重算和日志在计时外。原始分数错误、回退或不合法的动作都会中止验证。原生门槛为每批至少节约 10% 总用时，单步 P99 增幅不超过 10%，180 秒以内且联合峰值常驻内存不超过 512 MiB。第三批两版均无流局，同牌换队后胜局积分 0.5、净分 0，这是逐步一致产生的对称结果。样本无差异不能给出总体强度的非劣证明。
- ranking、guandan 和 pp45 各加一次 `--uniform`，与逐批打包对照。只对引擎提供的等权整数行复用固定布局，不将后验概率取整。ranking 核对最终选择，用途是识别不值得迁移的小操作。guandan 和 pp45 计时范围见报告 scope，性能退化标为 hold 并以 1 退出，diagnostic 仍需更多证据。运行错误或缺资产不能计为通过。
- 资产文件不是策略数量。未测试项继续按模型归属、规则、预算和可用权重核验。对近似或改变策略的路径需另行冻结对手、牌组、非劣界及多重比较协议，按副报告胜率和净分差的区间。第三方权重不随本实验发布。

## 第二轮复核边界

- [linear](results/linear.json) 和 [Phase 2](results/phase2.json) 使用开发包的 `NativeLinear` 和 `NativeTanh`。前者只计算点积，后者按本机 Python 的求和顺序计算两层。缺少对应符号、分数不完整或非有限时中止。原有浮点加权、概率归一化、规则和缓存语义保持原样。
- [独立计时](results/value.json)使用两批新牌，首个种子分别为 92008001、92009001。每配置每批原版和候选分别用新进程，次批反转次序。计入首次模型和动态库加载、观测、编码、选择和状态推进。排除进程启动、模块导入、摘要、日志与评分复算。526 个非强制决策中 525 次实际推理，一次命中同一进程内的既有预测缓存。两批分别要求轨迹一致、总耗时至少下降 10%、P99 增幅至多 10%、每个进程不超过 180 秒和 512 MiB。本轮 net1 的 P99 为原版的 43.4% 和 37.2%，net2 为 55.3% 和 54.6%。这些小批次不足以估计线上长尾。
- [历史策略](results/history.json)要求独立准备校验过的本地资产，按配置启动新进程以隔离全局原生模型。V14 显式校验选中网络、冻结配置以及 packed 版本。清单校验只能证明资产一致。没有进入替换分支的模型不会计入命中，所有实际状态可用 `benchmarks.backend.coverage` 按 ID 复查。

## 第三轮与运行次序有关的差异

[跑得快 V8](results/compact.json) 每配置四副，种子从 92011001 起。只替换真实推理返回的等权整数续打均值。冻结短名单、世界顺序和次级浮点比较。0、8、16、20 世界分别命中 0、29、28、25 次原生批次。共享缓存和观察代码均影响计时，本组只核对等价。

[掼蛋 V7](results/initiative.json)使用 initiative、take、lead、regain、keep、once 六个入口。双方采用同一配置，每队独立维护状态。四副诊断牌从 92012001 起，级牌 2 至 5。只替换 50 维观察上的 66 棵树求值，原样保留打分顺序、比较阈值和后续次序。逐位复核分数，逐步比较动作和完整后继，再比较结算。全部六配置的预测总用时降至原版的 78.7%，交换运行顺序复测为 76.3%。同期完整步骤的合计耗时却从原版的 116.7% 变为 85.0%。原版的预测只占总步骤时间的 1.45% 至 1.71%，加速这一处不足以解释上述变化。

[独立进程确认](results/initiative-trial.json)选用两批新牌，从 92013001、92014001 起各 8 副，级牌 2 至 9。每条路径各用新进程，第 2 批反转次序。计入载入权重、创建预测器和从观察到状态推进的耗时。排除解释器启动、模块导入、发牌、每副组建两队及记录摘要。对比全部动作、逐步状态、输入行、打分位模式和结算的完整轨迹摘要。单步耗时保留原值。门槛为每批总用时至多 90%、单步 P99 至多 110%，每进程 180 秒和 512 MiB 以内。下表为候选与原版的比值。六项均保留原实现。

| 配置 | 总用时第一批 | 总用时第二批 | P99 第一批 | P99 第二批 |
| --- | ---: | ---: | ---: | ---: |
| initiative | 0.994 | 1.001 | 0.920 | 0.979 |
| take | 1.022 | 1.017 | 0.981 | 1.038 |
| lead | 0.990 | 1.018 | 0.984 | 1.089 |
| regain | 0.974 | 0.989 | 1.050 | 0.997 |
| keep | 1.047 | 1.020 | 1.080 | 1.024 |
| once | 1.009 | 0.993 | 0.933 | 1.006 |

复用上文单线程环境。FOREST_LIB 指向本地树模型动态库，V7_MODEL 指向已获授权的原始模型，加载时核对清单与协议中的摘要。复跑掼蛋策略需要 NumPy。原始权重和动态库均未放进本目录。

```sh
python3 -B -m benchmarks.backend.compact --library "$CPU_LIB"
python3 -B -m benchmarks.backend.initiative --model "$V7_MODEL" --library "$FOREST_LIB"
python3 -B -m benchmarks.backend.initiative_trial --model "$V7_MODEL" --library "$FOREST_LIB"
```

## 第四轮新增的 26 个配置

四组共 3,699 步，每步对照动作、状态推进和最终结算。原版与候选使用同一批牌，配置间复用发牌种子。每组限时 180 秒。两次运行去除计时后，逐副轨迹摘要、调用数、模型和库摘要一致。共享缓存及验证代码影响计时，本轮只判断兼容性。所有新增配置均保留原实现。

| 原始报告 | 起始种子 | 每配置副数 | 步数 | 实际命中 | 核验内容 |
| --- | ---: | ---: | ---: | ---: | --- |
| [跑得快 V9、V10](results/continuation.json) | 92015001 | 4 | 288 | 4/5 | 98 批续打，630 个整数和，13,676 个单元。V9 pure 的 29 次网络调用没有续打 |
| [跑得快 V5 至 V7](results/student.json) | 92016001 | 4 | 87 | 2/3 | V5、V6 核对 290 个均值。V7 的 12 次推理保持浮点后验，未触发整数核 |
| [掼蛋 V8、V9](results/gd-policy.json) | 92017001 | 2 | 1,861 | 5/11 | V8 四档搜索的 60 次残局证书选优涉及 296 个评分。V9 mean-7 的 72 次合并涉及 212 个均值 |
| [三款游戏的规则策略](results/choices.json) | 92018001 | 4 | 1,463 | 7/7 | 783 次有多个候选的比较、30,067 个排序键、72 次最优同分。斗地主只计固定叫分后同型跟牌的最弱合法选择 |

掼蛋 V8 的 64 次采样档位只出现过一次残局证书。其内部搜索和网络均未迁移。三档 V8 Actor 与三档 V9 单头仍在既有原生代码内用 float32 打分和选优。排序实验仅编码次序，正负零保持同分，元组按固定宽度比较，超范围中止。排序键不能用于分数加总或后验加权。38 个未测项都声明了外部依赖。缺少运行证据时保留未测状态。

复用上文单线程环境与本机编译结果。ASSETS 指向同版的授权资产根目录，保持原有相对路径，勿加入模块搜索路径。运行前核对锁定摘要。V5 至 V7 需在 projects/pp45 下按 challenge 的构建脚本生成 student.so 和 posterior.so。V9 与 V10 还需要 compact、gpu 和 v10 的本机库。掼蛋需要 NumPy 和本机编译器。

```sh
python3 -B -m benchmarks.backend.continuation --library "$CPU_LIB" --assets "$ASSETS"
python3 -B -S -m benchmarks.backend.student --library "$CPU_LIB" --assets "$ASSETS"
python3 -B -m benchmarks.backend.gd_policy --assets "$ASSETS" --cpu "$CPU_LIB" --dense "$DENSE_LIB"
python3 -B -m benchmarks.backend.choices --library "$CPU_LIB"
```

## 第五轮外部依赖与局部选优

[静态核验](external_audit.py)从本仓库声明和锁文件读取摘要，在独立资产目录下以普通文件方式核对 12 类依赖。拒绝符号链接和多重硬链接。此次检查的 54 项中 42 项匹配、12 项缺失，含可选副本。38 个配置中有 32 个的直接输入匹配。文件匹配不表示已运行或取得再分发许可。脚本本身不下载、不执行外部程序，也不解包权重。静态报告中的 untested 仅表示该检查不提供运行证据。实际运行以 coverage 为准。

在 CPython 3.12.11、NumPy 2.3.0 和单线程环境下完成以下三组。每个配置两副，使用相邻种子。共 1,698 步，1,108 次候选比较，18,168 个参与选优的分数。调用原策略和同版本裁判，逐步比对分数、动作、后继与结算。第二次独立启动与归档的轨迹一致。权重仅从核验过的字节读取固定形状的数值数组。未从外部目录导入代码或反序列化模型对象。

| 组别 | 起始种子 | 配置 | 步数 | 原生比较 | 分数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [DouZero 三档、V5 和 V6 两档](results/dz-choice.json) | 92019001 | 6 | 423 | 298 | 2,301 |
| [FPDou、HyperDou、V7 和 V8 系列](results/hd-choice.json) | 92020001 | 17 | 939 | 602 | 4,859 |
| [DanZero 默认与安全策略](results/danzero.json) | 92021001 | 2 | 336 | 208 | 11,008 |

- 斗地主的固定合约由种子模 3 指定座位叫 1 分。equilibrium 使用原交互入口自动竞叫。bid123 使用各档的原叫分。第二组实际替换了 480 次合法出牌 token 的选优、74 次 FPDou 目标选优和 48 次竞叫选优。一个动作可能需要多次比较。V8 保留原顾问与搜索，V6 保留合作计划。掼蛋保留 float32 网络和残局纠正逻辑。
- [补充测试](results/endings.json)单列固定牌未触发的分支。按应用文档的 510262 重放，合作计划所用的均匀抽签流在两条路径都从 610041 开始，6 步采用合作计划。掼蛋从 92022001 起至多检查 64 副，级牌按 2 至 14 循环，第 7 副首次改选。该测试仅证明会走到相应分支，未并入主样本、覆盖计数或计时决策。
- **13 个配置仍未测**。跑得快 Kuapao 五档缺 model.js，RunFast 缺权重和推理库。掼蛋 AI7 两档和 DanLM 相关四档需要外部代码，当前实验只使用仓库内的数值适配器。斗地主 PerfectDou 需要 Linux x86_64 与 CPython 3.7 编解码环境。以上缺口不能由相近版本或其他平台的文件替代。
- 25 项均只验证了原分数上的选优，未替换整网推理。实验包含观察代码和共享缓存，保留原策略。暂列配置数不代表所有历史快照或动态构造方式均已盘清。

静态检查只需标准库。其余命令复用前述受信库和单线程环境。ASSETS 只用作文件来源，禁止放进 Python 导入路径。缺少必要文件时保留错误或缺口，不把输出覆盖到本目录的原报告。

```sh
python3 -B -S -m benchmarks.backend.external_audit --assets "$ASSETS"
python3 -B -s -m benchmarks.backend.dz_choice --assets "$ASSETS" --library "$CPU_LIB"
python3 -B -s -m benchmarks.backend.hd_choice --assets "$ASSETS" --library "$CPU_LIB"
python3 -B -s -m benchmarks.backend.danzero --assets "$ASSETS" --library "$CPU_LIB"
python3 -B -s -m benchmarks.backend.endings --assets "$ASSETS" --library "$CPU_LIB"
```
