# 棋牌服务发布的论文与开源依据

核对日期为 2026-12-26。本文关注三款游戏从训练结果到可用服务之间的检查。检索包括 OpenAlex 的 `Guandan reinforcement learning`、`DouDizhu card game`、`Paodekuai card game`，GitHub 的中英文游戏名与强化学习关键词，以及 PMLR、IJCAI、USENIX、arXiv 和上游项目文档。记录依据来自论文摘要、实现文件和官方文档。仅有检索结果而无法确认原文的条目未作为结论。公开索引会更新，本文不主张覆盖全网或复现所有模型。

## 三种游戏需要各自的验收

| 直接证据 | 核对到的差异 | 发布决策 |
|---|---|---|
| [OpenSpiel 论文](https://arxiv.org/abs/1908.09453) 与 [游戏接口](https://github.com/google-deepmind/open_spiel/blob/master/open_spiel/spiel.h)，[RLCard 论文](https://arxiv.org/abs/1910.04376) 与 [斗地主环境](https://github.com/datamllab/rlcard/blob/master/rlcard/envs/doudizhu.py) | 多人不完全信息博弈可以共用外部接口。RLCard 仍按角色区分观测，并从当前局面提取合法动作。 | 复用一个服务和状态协议。各游戏负责出牌合法性、局面编码与效用。部署时逐个核对目录中的规则、游戏标识和组件摘要。 |
| [三人跑得快工程](https://github.com/kakajun/poker-game-fastrun-plus) 与 [推理导出检查](https://github.com/kakajun/poker-game-fastrun-plus/blob/main/tools/verify_numpy_net.py) | 上游为 48 张三人制。导出工具在有历史的局面比较 Torch 与 NumPy 前向值和最优动作。仓库 [PP45](../projects/pp45/) 采用双人 45 张、每人 15 张，另留 15 张。 | 保留 `qsai2_pp45_v1` 和原归档摘要。冒烟实测本地合法动作，未移植三人制权重。以后替换推理后端时，应另做相同局面的数值、并列动作和最优动作一致性试验。 |
| [DouZero，ICML 2021](https://proceedings.mlr.press/v139/zha21a.html)、[训练调度](https://github.com/kwai/DouZero/blob/main/douzero/dmc/dmc.py)、[推理入口](https://github.com/kwai/DouZero/blob/main/douzero/evaluation/deep_agent.py)、[OADMCDou，IJCAI 2024](https://www.ijcai.org/proceedings/2024/660) | DouZero 以并行采样、动作编码和深度蒙特卡洛训练，在推理时从每手不同的合法动作集合中选招。OADMCDou 的训练包含额外信息指导。 | `DDZ54-call-v1` 的现有验收覆盖叫分和叫分之后的出牌、分析。训练期信息与对局可见信息应分离。不能用只调用叫分的结果证明出牌策略能用。当前服务未加载外部 checkpoint。 |
| [GuanZero 预印本](https://arxiv.org/abs/2402.13582)、[开源掼蛋评估实现](https://github.com/MonadMorph/guandan-RL/blob/main/evaluate.py)、[GuanDan 自博弈复验预印本，2026-10](https://arxiv.org/abs/2610.29411) | 牌局行为会受编码和奖励选择影响。复验研究中，单个选定模型的优势并未稳定延续到多次重复训练。开源评估脚本亦有其特定队友、轮转和评测设定。 | `GD108-v1` 通过冒烟仅表示服务能处理该规则。更强的结论应按同局换座、队友配对、独立种子和整场指标另做评测。该开源脚本与两篇论文各自独立。 |

[服务端冒烟](../services/app.py) 检查所选策略返回的下标，实际让裁判执行动作并触发分析，带教学时还要返回可读判分。部署端的 [smoke](runtime.py) 另外检查应用实际注册的每款游戏。题库判分与数据库持久性分别验收。[回归测试](test_deploy.py) 使用相同浏览器会话标识提交两次答案，经过单项更新和回滚后读回进度与当时的组件摘要。完整对局强度仍以 [独立评测](../benchmarks/) 为准。

## 版本、资源与恢复

| 上游依据 | 应用到本仓库 | 限制 |
|---|---|---|
| [TensorFlow Serving 论文](https://arxiv.org/abs/1712.06139)、[版本切换策略](https://github.com/tensorflow/serving/blob/master/tensorflow_serving/core/availability_preserving_policy.cc) | 保留现有实例，用副本和临时端口先实测候选，再切换正式端口。正式启动失败时尝试重启旧版本。 | 预热期短时占用两套资源。共用固定端口会有短暂中断。 |
| [Clipper，NSDI 2017](https://www.usenix.org/conference/nsdi17/technical-sessions/presentation/crankshaw)、[Clockwork，OSDI 2020](https://www.usenix.org/conference/osdi20/presentation/gujarati) | 分离部署开销、就绪等待和实际推理。限制数值库线程，按实际策略进行冷启动检查。 | 当前没有动态批处理调度器。一次冒烟无法推出并发吞吐或尾延迟。引入缓存前还要隔离用户、公开信息、规则和组件版本。 |
| [TUF 1.0.37](https://theupdateframework.github.io/specification/latest/) 与 [python-tuf 客户端](https://github.com/theupdateframework/python-tuf/blob/master/tuf/ngclient/updater.py) | 外部包先用可信摘要或分离签名验证，再按文件、组件和整套运行版本独立复核，限制归档路径和大小。 | 目前是管理员显式管理的单机发布，未实现 TUF 的角色委派、元数据过期、密钥轮换与防重放链。 |
| [pip 安全安装](https://github.com/pypa/pip/blob/main/docs/html/topics/secure-installs.md)、[pip download](https://github.com/pypa/pip/blob/main/docs/html/cli/pip_download.rst)、[NumPy 2.3.5 发布元数据](https://pypi.org/pypi/numpy/2.3.5/json) | 只安装已声明版本的二进制 wheel。发布机可指定 CPython ABI 和 Linux 平台，安装机从包内离线选择。 | 锁中列出 macOS、Linux x86_64/arm64 发行文件的摘要。实际编译和动态链接仍依赖目标设备。 |
| [SQLite Online Backup API](https://sqlite.org/backup.html)、[Compose 项目名](https://docs.docker.com/reference/cli/docker/compose/)、[Compose 服务规范](https://github.com/compose-spec/compose-spec/blob/main/05-services.md) | 对运行中数据库使用在线备份，试运行检查表结构、行数与一致性。Compose 使用单独的项目、绑定数据目录、回环端口和资源限制。 | 回滚不会还原旧数据库。结构性迁移仍需专门发布流程。配置通过解析也不能证明容器实际启动。 |
| [Microsoft WSL 命令](https://learn.microsoft.com/en-us/windows/wsl/basic-commands)、[NVIDIA CUDA on WSL](https://docs.nvidia.com/cuda/wsl-user-guide/index.html) | 跨平台 wheel 包面向 WSL2 Linux，预检可以列出 nvidia-smi 提供的设备、驱动和显存。 | WSL 的 nvidia-smi 指标可能有限。当前服务没有 GPU 推理依赖，不能凭显卡型号推断延迟改善。 |

### 可追溯的源码快照

下列标识是读取文件时 GitHub 返回的 blob SHA 前 12 位，供核对链接上游是否变化。没有引入第三方模型、源码副本或额外运行依赖。

| 文件 | blob 前缀 |
|---|---|
| RLCard `rlcard/envs/doudizhu.py` | `0f46d232217f` |
| OpenSpiel `open_spiel/spiel.h` | `41833de5f404` |
| FastRun `tools/verify_numpy_net.py` | `3767cd9b10f5` |
| DouZero `douzero/dmc/dmc.py`、`douzero/evaluation/deep_agent.py` | `2a05aaa8ce63`、`88679928ce56` |
| guandan-RL `evaluate.py` | `106da434aded` |
| TensorFlow Serving `availability_preserving_policy.cc` | `dc61517412a6` |
| python-tuf `tuf/ngclient/updater.py` | `f70c10b3c0d1` |
| pip `secure-installs.md`、`pip_download.rst` | `a1962687439b`、`f3d448fb9df1` |
| Compose `05-services.md` | `0faa27628973` |
