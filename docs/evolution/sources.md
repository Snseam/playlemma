# 04　论文、开源实现与实验清单

[总设计](README.md) · [研究循环](learning.md) · [独立验收](evaluation.md)

核对日期为 2026-12-27。这里按设计决策挑选原始论文、项目文档和实现文件，未穷举所有研究，也未下载或运行第三方权重。外部结果均属作者报告。可阅读源码、可以部署权重、可以从对局训练、可以公开再分发是四项不同的判断。

## 一、优先进入实验队列的四项工作

### 1　让一次失利产生可验证的改动

[A Lesson Is a Hypothesis，2026-12-22 预印本](https://arxiv.org/abs/2612.36782) · [方法与配对消融](https://arxiv.org/html/2612.36782v1)

作者用反事实重演定位代价较高的决策，把经验写成可执行改动，再与不提供该经验时产生的改写比较。论文区分单项补丁效果与整次程序搜索的成绩，掼蛋上的正向表现仍有不确定性。不能把完整系统的比赛排名归给某一条经验。

**在 PlayLemma 先试。** 固定主力程序，对一次有证据的历史推断错误做三组。原程序、看过诊断的改写、屏蔽该诊断的同预算改写。固定生成器、次数、允许的函数、开发牌和对手。先比较改动能不能赢，再比较诊断本身是否值得进入长期知识库。若两种改写同样好，只保留已验证的候选，不给这条解释记功。本次未确认可直接使用的作者权重或代码包。

### 2　用已有的跑得快搜索，验证推断与预算分配

[PerfectPaoCPP，固定提交 1154fdd](https://github.com/esrrhs/PerfectPaoCPP/blob/1154fdd6790be61d50f3c3f8e32443d2faf643eb/README.md) · [根节点先验和过牌约束](https://github.com/esrrhs/PerfectPaoCPP/blob/1154fdd6790be61d50f3c3f8e32443d2faf643eb/src/pdk/pimc_ai.cpp#L416-L494) · [MIT 许可文件](https://github.com/esrrhs/PerfectPaoCPP/blob/1154fdd6790be61d50f3c3f8e32443d2faf643eb/LICENSE)

上游用网络先验引导搜索，按过牌信息筛除不可能的暗牌假设。其规则为湖南三人、48 张、每人 16 张，PP45 为两人、45 张、每人 15 张，另外 15 张局外牌。上游采样循环有 24 次上限，不能把最后一份抽样必然相容当作前提。许可证文件可核，具体模型资产和训练来源需另核。

**在 PlayLemma 先试。** 本地已经有[过牌约束](../../projects/pp45/pp45/belief.py)和[根网络引导的首手筛选](../../research/pp45_league/opening.py)。新问题是已知相容集合后，怎样按对手行为加权、把时限内的推演分配给最难区分的动作。按[四组实验](learning.md)隔离两项变化。相容检查未通过的假设绝不能进入续打，采样用尽时保留旧策略。分开测相容性、预测校准、动作差异和等时整局收益。

### 3　训练估计器能否降低重训波动

[GAE Falls Short in Imperfect-Information Self-Play Reinforcement Learning，2026](https://arxiv.org/abs/2605.19235) · [论文第二版的斗地主实验](https://arxiv.org/html/2605.19235v2) · [VRPO 实现 acdcf19](https://github.com/AtaraxosAI/doudizhu/blob/acdcf199cf422e2b683cb22142b8e7cb33b14460/marvel/training/vrpo.py) · [MIT 许可文件](https://github.com/AtaraxosAI/doudizhu/blob/acdcf199cf422e2b683cb22142b8e7cb33b14460/LICENSE)

论文用 Expected SARSA(λ) 对动作采样噪声取期望，保留 PPO 的截断目标。公开实现中可见集中式 Q 评价网络。作者报告了斗地主上的收益。这里没有核实该提交与论文所有运行配置完全相同，也未验证可直接部署的权重。

**在 PlayLemma 后试。** 先有可复现的 PPO + GAE 对照，再在同一动态合法动作集合、环境步数、训练资源与网络容量下比较 VRPO。记录优势估计方差、训练耗时、不同训练组的整局净分、胜率和各个角色。若方差下降但相同训练成本下没有稳定收益，就暂停。优先做斗地主固定叫分的出牌赛，通过后再测完整竞叫。训练用的全局评价网络不得进入选手推理包。

### 4　用掼蛋研究校验“方法有效”这句话

[The Predictive–Optimization Gap in GuanDan Self-Play，2026-10-21 预印本](https://arxiv.org/abs/2610.29411) · [完整实验](https://arxiv.org/html/2610.29411v1)

论文报告，一个选定检查点在 1,000 对测试中有优势，但预登记的五组重新训练没有一组取得正增益。这里采用其实验区分，未复核作者全部汇总值，也未确认可直接复现的代码与权重。

**在 PlayLemma 先用其验收思路。** 把能否预测整场进度、把预测用于奖励后能否改善策略、某次训练产物能否上线分开检验。用相同局序、进还贡、升级与过 A 规则成对重训。只有单副数据时，不声称能改善整场胜率。

## 二、系统部件参考

| 决策 | 论文或上游实现 | 吸收的做法与边界 |
|---|---|---|
| 如何开放给独立开发者 | [Botzone 运行与交互文档](https://wiki.botzone.org.cn/index.php?title=Bot)、[lichess-bot 客户端](https://github.com/lichess-bot-devs/lichess-bot/blob/master/lib/lichess.py) | 借鉴明确的机器人交互、资源限制、挑战事件流、限流退避和请求超时后避免重复邀约。首期允许外部选手自托管。公开文档不构成向该站主动约战的许可 |
| 各种游戏如何共用入口 | [OpenSpiel 的游戏、动作与信息接口](https://github.com/google-deepmind/open_spiel/blob/master/open_spiel/spiel.h) | 分开真实状态、观察、信息集和合法动作。适配器负责语义，不把手牌信息或动作文本交给通用程序猜测 |
| 如何避免新主力忘记旧对手 | [AlphaStar 团队技术说明，2019](https://deepmind.google/blog/alphastar-grandmaster-level-in-starcraft-ii-using-multi-agent-reinforcement-learning/)、[PSRO，2017](https://arxiv.org/abs/1711.00832)、[OpenSpiel 迭代步骤](https://github.com/google-deepmind/open_spiel/blob/master/open_spiel/python/algorithms/psro_v2/abstract_meta_trainer.py#L185-L194) | 主力和专门揭示弱点的对手并存。训练新反应、更新经验收益表、再计算训练混合。只借鉴机制，轻量抽样无法保证达到全局均衡 |
| 多人策略的循环克制 | [α-Rank 与 PSRO 的多智能体训练研究，2019](https://arxiv.org/abs/1909.12823)、[OpenSpiel PSRO 实现](https://github.com/google-deepmind/open_spiel/blob/master/open_spiel/python/algorithms/psro_v2/psro_v2.py) | 同时观察对战矩阵、角色和阵容。只有数据覆盖足够时再试更复杂的对手采样，模型排名不能替代逐对手回归 |
| 怎样把自战和发布分开 | [KataGo 自博弈训练说明](https://github.com/lightvector/KataGo/blob/master/SelfplayTraining.md) | 复用自博弈、洗牌整理、训练、导出和新旧网络对局这条工序。上游的验收步骤可选，本设计把独立验收设为自动发布的前提 |
| 不完全信息搜索 | [ReBeL，2020](https://arxiv.org/abs/2007.13544)、[上游开源范围](https://github.com/facebookresearch/rebel/blob/main/README.md)、[Student of Games，2023 版](https://arxiv.org/abs/2112.03178) | 研究公共历史下的信念分布、有限搜索和自博弈。ReBeL 代码仓库只覆盖吹牛骰子，双人零和理论不能直接证明三人叫分或四人合作牌局的结论 |
| 大量动态合法动作 | [DouZero，ICML 2021](https://proceedings.mlr.press/v139/zha21a.html)、[训练实现](https://github.com/kwai/DouZero/blob/main/douzero/dmc/dmc.py) | 按角色学习、合法动作编码、并行采样和终局监督适合作为可理解的基线。叫分和出牌仍需要分别验收 |
| 自动改进算法 | [AlphaEvolve 白皮书，2025](https://arxiv.org/abs/2506.13131)、[OpenEvolve 社区实现](https://github.com/algorithmicsuperintelligence/openevolve/blob/main/README.md) | 在限定区域生成程序，独立评估，保留多样候选与失败反馈。OpenEvolve 项目自述和原作者白皮书是两种来源。标记代码区块不能替代运行隔离 |
| 如何控制试验成本 | [Stockfish Fishtest 任务分配](https://github.com/official-stockfish/fishtest/blob/master/server/fishtest/rundb.py)、[SPRT 实现](https://github.com/official-stockfish/fishtest/blob/master/server/fishtest/stats/sprt.py) | 借鉴成组派发、固定样本与顺序试验分开管理。棋类 Elo 的似然模型不直接适用于含炸弹倍率的配对净分，首版固定样本 |
| 如何避免连续择优 | [Adaptive Data Analysis，2015](https://arxiv.org/abs/1506.02629)、[少量重训的评估风险，2021](https://arxiv.org/abs/2108.13264)、[有界均值投注法](https://arxiv.org/abs/2010.09686)、[置信序列](https://arxiv.org/abs/1810.08240) | 隔离正式牌，跨轮记账，区分换牌和重训。文中检验预算、比例集合和灰度门槛是本项目的方案选择，未获论文背书 |
| 持续发现新材料 | [arXiv API](https://info.arxiv.org/help/api/user-manual.html)、[OpenAlex 过滤](https://help.openalex.org/api/filtering/)、[GitHub Releases](https://docs.github.com/en/rest/releases/releases) | 新发和修订分别检查，按论文与仓库版本去重。发布列表不覆盖所有标签或源码变更，需要同时关注关键提交 |

### 核对过的源文件标识

分支链接会更新，以下为核对时的 Git blob SHA 前 12 位，表示该文件内容。它们不是完整项目提交号。正式复现另锁完整提交、依赖和模型摘要。

| 项目 | 路径与摘要前缀 |
|---|---|
| lichess-bot | `lib/lichess.py` · `040b9bf8755d` |
| OpenSpiel | `spiel.h` · `41833de5f404`，`abstract_meta_trainer.py` · `25c9e5aa55cf`，`psro_v2.py` · `a8d13879feb0` |
| KataGo、ReBeL、DouZero | `SelfplayTraining.md` · `a69b954ee101`，`README.md` · `9cb2dae086d3`，`dmc.py` · `2a05aaa8ce63` |
| OpenEvolve、Fishtest | `README.md` · `80fb454d826c`，`rundb.py` · `55c018213124`，`sprt.py` · `e9ceaa4909de` |
| PerfectPaoCPP、VRPO | `pimc_ai.cpp` · `60ebeb7e0a0c`，`vrpo.py` · `b2986f27da5d` |
