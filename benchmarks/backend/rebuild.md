# 从干净版本复跑三款游戏 · 2026-12-29

**保留所有服务的原路径。** 本机从 Git 重新编译，三款游戏均完成至少一条离线路径的逐步对照、同牌换边、结算与故障回退。原 12 个局部试用中 9 个重过原门槛，1 个性能不稳，2 个缺权重。原 13 个未测中补测 AI7 两档，仅验证最终选优，仍有 11 个未测。没有棋力提升或上线结论。

| 范围 | 正确性与实跑 | 性能与保留项 |
| --- | --- | --- |
| DDZ54 V4、V4.1 | 每版 2,193 步。分别命中 1,449 和 1,448 次，15,719 和 15,717 个原始分数逐位一致。逐步动作和后继、逐局轨迹与结算、最后一批同牌换队一致 | 6 批总耗时为原版的 24.20% 至 27.77%，最近秩 P99 为 19.80% 至 30.58%。两档可局部试用 |
| PP45 net1、net2 | [原评分器](rebuild/value.json)、[同集修复](rebuild/value-fixed.json)、[换座](rebuild/pp-pairs.json)核对 1,004 步、525 次命中、8,759 个分数。[独立确认](rebuild/value-confirm.json)和[换座](rebuild/pp-confirm.json)核对 953 步、476 次命中、8,512 个分数。逐位和整局均一致 | 修复后同集总耗时为原版的 44.76% 至 62.48%，P99 为 45.31% 至 80.73%。确认总耗时为 48.29% 至 72.69%，P99 为 42.69% 至 80.98%。两档可局部试用 |
| GD108 V8 三个 Actor、V9 三个单头 | [首测](rebuild/gd-lookup-1.json)与[反序](rebuild/gd-lookup-2.json)核对同一批 26 副，合计 10,281 次查找和 83,963 个返回分数，重复不增加样本。只替换合法动作生成和首条匹配。另对 [a1-400 两队换边](rebuild/gd-pairs.json)核对 2,192 步、1,745 次查找、23,442 个分数及终局 | a1-400 四组含装载耗时为原版的 15.37% 至 28.38%，P99 为 6.04% 至 17.58%。V8 三档与 V9 s1-7、s2-7 可局部试用。V9 base-0 反序 92029001 组耗时为整表还原的 109.39%，保留原路径 |
| [GD108 AI7 两档](rebuild/ai7.json) | 各 13 副、1,221 步、867 次原生选优。safe 进入纠正条件 8 次，改选 0 次。保留原启发式、同分顺序及残局求解 | 只有最终选优命中，没有加速资格。未观测到实际改选 |
| 其余配置 | 13 项本轮阻塞，包括此前实测的 2 个 DanZero 与仍未测的 11 项。其余 110 项只沿用历史证据，逐项列明命中的计算 | 不计作本轮通过。默认替换 0 项 |

## PR 复审回归

上表的 9 个局部试用来自原始重建。复审时另做两次回归，均跳过独立确认和 AI7 外部源码执行。两次的 PP45、GD108 换边、故障输入与五项报告变异结果逐字节符合留档。DDZ 六批均达标。GD108 V8 a1-2000-actor 的 92030001 组在正序测试中，含装载的查找耗时第一次为整表还原的 169.28%（209.02 对 123.48 毫秒），第二次为 48.58%（35.18 对 72.42 毫秒）。第一轮未达到相对耗时门槛。该档与 V9 base-0 均继续使用原路径，不以复测覆盖较差的结果。

复跑时，非计时结果须与冻结的对照、换边和逐局轨迹一致。只改种子编号无法将回归集作为确认集。串行计时之和不能超过实际墙钟。跳过独立确认时，已失败的回归仍标为 `retain_original`。AI7 另按完赛顺序核算四座积分。新版 DDZ 驱动仅在逐位核对成功后累计命中。历史耗时复现仍使用清单里的原提交和源文件摘要。

## 当前服务与历史样本

[主线 4df9f44](https://github.com/Snseam/playlemma/commit/4df9f444f1ac99725c556d50463cd8c601a43790) 引入了[同牌换座发布](../paired-release.md)。在仓库根目录执行 `python3.12 -BS -m benchmarks.backend.inventory` 时，`registries` 用于还原历史清单，`current_service_profiles` 列出当前 12 个可选入口（含条件入口），`service_routes_outside_replay` 单列下表五条尚无 Chalkstub 实测的路径。分派测试使用替身隔离模型，不提供加速证据。

| 游戏 | 新入口 | 路径与回退 |
| --- | --- | --- |
| 跑得快 | p8 | 可选 P8，使用两套续打策略复核分差 |
| 跑得快 | p3 | 可选 P3，standard 仍走 V12 deep |
| 掼蛋 | omni | 有 clang++ 时列出。单副走 V12 Omni，进贡或抗贡走 V2 |
| 斗地主 | standard、fast | 原生可用时分别走 V9 搜索和快棋。不可用时分别回退到 V4.1 和 V1 |

离线跑 V4.1 与 V1 时直接指定相应版本，避免把 V9 误当作旧对照。原始清单 123 个源码摘要中，三个适配器以外的 120 个与本次主线相同。严格复核先检查原始清单摘要，再按主线三个适配器的新摘要核对当前 123 个来源。已归档的旧结论和输入均保留。

## 复算留档，不加载权重

从本仓库根目录执行。第一条命令核实原始 [47 份报告](results/)与[独立摘要](results.sha256.json)，第二条复核[本轮报告](rebuild/)和[留档摘要](rebuild.sha256.json)。第三条从注册表、源文件、资产观察和报告重算[逐项清单](rebuild-ledger.json)。标准库检查只能证明留档一致。实跑还需要下一节的数据和工具链。

```sh
export PYTHONPATH="$PWD/projects/pp45"
python3.12 -BS -m benchmarks.backend.coverage
python3.12 -BS -m benchmarks.backend.rebuild_audit
python3.12 -BS -m benchmarks.backend.rebuild_ledger --check
python3.12 -BS -m unittest discover -s benchmarks/backend -t .
```

- [1e5f432](https://github.com/Snseam/playlemma/tree/1e5f4327406391d44ef840477f5fdccaa73ffd73) 的临时副本分别减一个样本、将候选 P99 改为原版十倍、清空 limits、写入全零模型摘要、清空 games。[五次均被接受](rebuild/coverage-before.json)，[acc08ee 修复后全部拒绝](rebuild/coverage-after.json)。[核验器](evidence.py)按版本、规则、来源文件、模型、库、批次和配对逐项检查，重算总时长、P50/P95/P99、资源门槛及结论。整批历史摘要防止两侧一致篡改。PP45 另核实样本、分数、计数和内存。GD 试用沿用独立的两轮联合判定。此次没有改写旧报告或重新授予旧资格。
- [PP45 预登记](replay-protocol.md)固定于 `c715d6a`。应用 `acc08ee` 和框架 `5dea9a1` 在 92008001 第一次决策有 63 个动作。原版选 0，旧实验[缺库及末行 NaN 均中断](rebuild/fault-old.json)。框架 `2f27596` 令失效的 OptionalTanh 返回 None 并隔离实例，应用 `ed061c2` 从未修改的观察重新编码整批。[两网及 DDZ 两版](rebuild/fault-fixed.json)均恢复原动作和后继，缺库与损坏各一次回退、零命中。GD108 损坏首个手牌字节或移除库时也恢复原动作和后继。退出作用域后再次调用原策略。
- [驱动验证](rebuild/driver-check.json)另记命令墙钟、峰值、极值与输出摘要。首次整套运行在 GD 换边处缺少归档内的 PP45 模块路径，修正后从空目录重新运行。此次没有重用确认牌。V9 base-0 在驱动验证时快于整表还原，首次失败仍保留。驱动验证不更改试用资格。
- 本机干净归档的应用测试共 206 项。仅标准库时跳过 9 项。带本轮原生库和 NumPy 后 202 项通过，4 项跳过，涉及其他 PP45 root 和 V7 实验库。PP45 核心归档 327 个文件校验通过。
- 日常 CI 核对留档清单摘要、注册表、实际路由与源码路径集合。跑得快过牌与 V14 的历史报告按原始文件摘要核对当时的源码清单，新测量仍须匹配当前源码。单独运行 `rebuild_ledger --check` 还会逐字节核对 123 个来源文件。对照原始版本时应使用包含清单所列提交的完整 Git 历史。

## 用本机已获授权的数据重新测量

使用保留历史的两个 Git 检出。[Chalkstub 交付](https://github.com/Snseam/Chalkstub/tree/a5ff63124dede5c9d37369fa44fab74c0558c211)包含从 `1e6c292` 起的全部框架提交。应用需保留 [950929f](https://github.com/Snseam/playlemma/tree/950929f166bfefa7127eb9b340769156b2960e69) 及其祖先。在[版本清单](rebuild/build.json)中可核对完整提交、编译器以及当次本地库摘要。每次运行从指定提交导出到新的临时目录，构建新库并记录本次摘要。构建路径可改变动态库的字节。身份按当次编译产物、源文件和冻结行为核对。

复跑驱动为每次构建和计时创建独立进程组，超时会终止这一组。手动运行旧版掼蛋、跑得快原生适配器时，仅传入本地可信构建的库路径。Python 3.12 遇到循环符号链接时可能在路径解析阶段终止，普通文件缺失的回退结论不覆盖这种情况。

- 计时环境为 macOS arm64、Apple Clang 21、CMake 4.5.2、Python 3.12.12。掼蛋原策略对照另用 Python 3.12.11 与 NumPy 2.3.0。需要 Git、C++20、系统 time。驱动强制单线程、隔离 Python 路径。不同平台可复核报告，不能套用此计时结论。
- 数据根目录与源码目录分开。DDZ 模型由应用归档提供。PP45 从归档数据的 `projects/pp45/phase2_data/` 读取 `value_1.json`、`value_2.json`、`opponent_model.json`，与 [SHA256SUMS](../../projects/pp45/SHA256SUMS.json) 比对。这三份可从已有本地 Git 历史 `3423c6852c3e395366f1842d8a0ce27b101a7cb9` 取得。
- GD 使用本地独立数据归档的 14 个文件。包括 `benchmarks/guandan/v8/a1/` 的 actor-400、actor-2000、belief、return 和 a2 的 actor-2000，均为 bin。另有 v9 的 policy.bin，以及 s1、s2 各自的 plan.json、selected.json、log.jsonl、net-11.bin。[校验器](gd_policy.py)逐项比对 [V8](../guandan/v8/protocol.json)、[V9](../guandan/v9/protocol.json) 和[应用清单](../../manifests/assets.json)。不会加载数据目录的库或模块。
- AI7 是单独的代码输入。可选传入人工审查过的 [mysolve.py 原版](https://github.com/submit-paper/Danzero_plus/blob/e2b900b01096e0743de945f9963df35cd544f36d/wintest/ai7/mysolve.py)。运行前核对两处独立摘要。未传入时标为未执行。没有自动下载、安装、上传或切换服务。

设置 `CS`、`ASSETS`、`GD_PY` 和可选 `AI7` 为相应的本机绝对路径。输出必须在仓库外。以下默认只重跑回归，PP45 会明确记录未执行确认。去掉 `--skip-confirmation` 可复跑原确认集，只作回归，不能再次作为独立新输入。

```sh
set -eu
export PYTHONPATH="$PWD/projects/pp45"
DEST=$(mktemp -d)
set -- --framework "$CS" --assets "$ASSETS" --gd-python "$GD_PY" --out "$DEST/replay"
if [ -n "${AI7:-}" ]; then set -- "$@" --source "$AI7"; fi
python3.12 -BS -m benchmarks.backend.rebuild_run "$@" --skip-confirmation
cat "$DEST/replay/run.json"
```

全量资产复查另需本地完整归档。使用 `python3.12 -BS -m benchmarks.backend.rebuild_inputs --assets "$ASSETS" --source "$AI7"`，对比[当次结果](rebuild/inputs.json)。数据缺失会使相关步骤失败或标出缺口，不填入其他模型。离线脚本仅在单进程同步调用期间临时替换函数。**关闭**时直接使用原策略，退出脚本或作用域即可恢复。任何测量回退都失去资格。要重新建立修复前对照，可从干净的原提交再导出临时副本，无需回退工作区或更改默认服务。

## 预算及证据边界

DDZ 每版按 92001001、92002001、92003001 各 16 副。最后一批每副换边。测量覆盖决策和推进，原始分数复核另计。总时间不高于原版 90%，最近秩 P99 不高于 110%，每批 180 秒及 512 MiB。最大批内墙钟 2.35 秒以内，峰值低于 32 MiB。PP45 同集为 92008001、92009001，确认集为 92121001、92122001，每组每网 16 副。按原门槛、冷进程、首用加载及观察至推进计时。八组均过线，最长子进程含启动 0.61 秒以内，父进程峰值小于 32 MiB，子进程小于 48 MiB。

GD 两批各 13 副，起点 92029001、92030001，覆盖 2 至 A。两次轮换顺序，逐组同时要求含装载总耗时至多原版 90%、单步 P99 至多 110%、快于整表还原。两轮计时分别为 24.45、27.33 秒，单轮限制 240 秒。单个工作进程峰值低于 56 MiB，最大装载 23.37 毫秒。内存按进程记录，未做跨进程峰值相加。三款的同牌换边用于核对结算，不能将重复牌计作新增对战样本。

## 分母与解锁条件

[清单](rebuild-ledger.json)保留 PP45 65、GD108 37、DDZ54 33 个具名配置。39 个注册来源以游戏和参数去重。原实验的 9 个服务档与 13 个跑得快竞技场入口中，重合为 V11 selected、V12 deep、win、net、balanced。当时的斗地主服务 standard 经 V4.1，内部同名入口是 V2。[路由测试](test_rebuild.py)在加载重型策略前核对真实分派，不能计为模型命中。

每个配置可按键查询别名、注册位置、规则、角色、入口、预算、权重、外部文件、历史覆盖和本轮结论。历史的 122 项命中包括共享求和、最后选优等局部计算。单靠这些记录不会升级资格。原检出直接满足 56 个必要文件中的 14 个，另 42 个由独立本地归档补齐。主线 4df9f44 提供其中 19 个，实际可用数以本地盘点为准。另列的 110 个未归属文件均有逐文件用途或缺口、代码依据与摘要，均不给配置增加覆盖。它们与本轮未重跑的 110 个配置分属两个清单。

1. 旧试用 DanZero default、safe 都缺双摘要锁定的 q_network.ckpt。原始测试保留。补齐受信权重后还要在独立的严格 float32 构建上验证。
2. 跑得快 Kuapao K0、K8、K48、pure、K8fast 缺 model.js，模拟器与 FMA 版本按原配置核对。RunFast 只有导出描述，缺 best.pt、导出权重与推理库。重新导出和构建后须独立锁定。
3. 掼蛋 DanLM default、safe、plus 与 V6 belief 缺原模型、编码器、网络定义和许可。需核对非商用研究约束与参考样例。PerfectDou 缺三角色 ONNX、字典、Linux x86_64 CPython 3.7 编解码环境和握手。以上是本地授权范围的缺口，不推断其他位置是否有文件。
4. 动态部分按[实际协议](rebuild_inputs.py)核对。V12 strict 需 e11，adaptive 选 safe，V9 mean-7 需两头，V14 dev6 还核对采样与计时配置。V10 另三个 wide 权重缺失且不在正式工厂内。V14 dev1 至 dev5、按摘要生成的进化策略及规则变体需分别冻结参数与引擎后另测。未穷举生成空间。

旧实验见[原基线索引](https://github.com/Snseam/playlemma/blob/1e5f4327406391d44ef840477f5fdccaa73ffd73/benchmarks/backend/README.md)。[框架后续验收](https://github.com/Snseam/Chalkstub/blob/a5ff63124dede5c9d37369fa44fab74c0558c211/docs/audits/2026-12-29-playlemma.md)独立跟踪。[PR 3](https://github.com/Snseam/playlemma/pull/3) 交付离线实验，未验收项继续由 [Issue 2](https://github.com/Snseam/playlemma/issues/2) 跟踪。
