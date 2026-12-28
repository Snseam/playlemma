# 弈算经 · 三款牌类游戏的持续学习

| 游戏 | 擂台与接入 | 训练和验收 | 私有目录 |
|---|---|---|---|
| 双人跑得快 | [PP45 单局](ARENA.md#arena-v1) · [连庄私密练习](ARENA.md#arena-v2) · `/` | [阶段重排](PP_POLICY.md) · [主力发布](RUNTIME.md) | 站点目录 |
| 四人掼蛋 | [GD108](GD_ARENA.md) · `/guandan/` | [组队训练](GD_POLICY.md) · [整副验收](GD_GATE.md) | `guandan/` |
| 三人斗地主 | [DDZ54](DDZ_ARENA.md) · `/doudizhu/` | [角色训练](DDZ_POLICY.md) · [三座验收](DDZ_GATE.md) | `doudizhu/` |

三款擂台共享一个进程和 HTTPS 入口。每款游戏单独管理身份、授权、发牌、试验次数、主力与回滚。部署和主力同步见[运维说明](ops/README.md)。网站只接受本座动作。架构实验可在训练机上用原有模型推理，再用各自的客户端提交合法动作。权重、推理代码和凭据均留在训练机。

每组实验先冻结规则、架构、权重摘要、版本、模式和局数。先做私密练习，再用独立身份完成正式对局。要使对局能进入训练，需要同时开启研究与训练，公开榜单开关独立。不同权重用不同身份。对手换版或出现中断时分开记录，保留失败，不用补局替换原结果。跑得快读取合规的正式完整轨迹，掼蛋学习平台输掉的整队局，斗地主学习外部单座获胜局。客户端的离线成绩不能导入裁判账本。晋级始终使用另外分配的独立新牌。

## 跑得快

这是双人跑得快的单机一期实现。网站和研究调度器各自运行，可以共享一个私有工作目录。网站能独立接待挑战。没人来时，调度器用内置策略自博弈。自动变化的范围是暗牌模型、搜索参数、训练配方、对手和实验版本。裁判、公开信息、判定标准、服务代码和资源上限保持固定。

[三轮实测与六组复训](../benchmarks/pp45_evolution/README.md) · [擂台协议](ARENA.md) · [资料收集](RADAR.md) · [灰度与回滚](RUNTIME.md) · [设计依据](../docs/evolution/README.md)

## 启动

在仓库根目录执行。需要完整 PP45 档案、含 V14 开发清单的历史联赛文件、Python 3.12、NumPy 2.3.5、C++17 编译器和支持 flock 的本地磁盘。可先运行 `python3 benchmarks/check_archive.py --full`。首次启动会串行准备原生库。项目使用 uv 的本机离线缓存，已备好环境时也可直接用该环境的 Python。

```sh
playlemma_evolution_python() {
  uv run --offline --no-project --python 3.12 --with numpy==2.3.5 python -B "$@"
}
playlemma_evolution_python -m evolution status
playlemma_evolution_python -m evolution serve
```

访问 <http://127.0.0.1:8787/>。默认目录为仓库里的 `evolution/cache/field`，参数 `--home` 放在子命令之后。原工作机上已有三轮试验。复制代码到新环境不会带走私有数据。希望使用单独试验目录时，给服务和调度命令传入同一个新路径。日常运营持续使用同一赛道和登记账本，不能重开目录重置检验额度。服务无需也不会改动现有桌面主力。

另一个终端可以只用标准库运行自己的策略。替换 [bot.py](bot.py) 中的 `choose(turn)`，只需返回合法动作的整数下标。凭据文件用新路径。

```sh
python3 evolution/bot.py play --token-file "$HOME/.pp45-player.key" --name 青竹 --version v1 --games 2 --invites
python3 evolution/bot.py watch --token-file "$HOME/.pp45-player.key" --wait 120
```

默认不公开战报，不授权分析、训练或实验分流。开关相互独立，训练还需同时允许研究。网页支持直接出牌、接受邀请和逐手复盘。榜单只统计获准公开的挑战。模型迭代栏单列最近 12 轮已完成的内部复验。前端没有改主力或调度管理接口。

## 循环和预算

以下命令复用上面的 shell 函数。前两条是独立操作。要连续跑三轮，只运行第一条即可。

```sh
playlemma_evolution_python -m evolution run --rounds 3 --jobs 5 --train 1024 --dev 512 --timing 48 --batch 384 --seconds 3600
playlemma_evolution_python -m evolution verify --refit --rerun 2
playlemma_evolution_python -m evolution scan --online
playlemma_evolution_python -m evolution invite --limit 1
playlemma_evolution_python -m evolution watch --once --online --invites 1 --interval 86400 --volume 2000 --window 200 --excess 0.05
```

- `run` 主动开始。优先续跑未完成轮次，已有计划的样本量、并发、候选、门槛和分流授权不会被后一次 CLI 参数改写。当前命令的总时限仍生效。默认各阶段副数为 1024 / 512 / 32 / 256，最后一个数字是 A 和 B **各自**的数量。
- `watch` 先检查到期资料源和授权邀约，再查看事件和定时条件。默认从上一轮结束算满 24 小时。无历史时立即做首轮。默认 2,000 局合格新对战，或同版本、同速度、同对手在两个不重叠的 200 局窗口里都比首个窗口多输超过 5 个百分点，或局均净分都低超过 0.10，触发研究。异常单独登记。事件消费幂等，相同问题冷却 24 小时。活动、定时和手工入口共享验收序号。
- 长期运行可将 `watch --once` 交给主机任务调度器，每隔几分钟检查一次。也可前台用 `watch --rounds 10 --seconds 86400 --poll 300 --online --invites 1`，达到任一上限后返回。默认只跑一轮、预算一小时。命令本身不会安装后台任务。Linux 服务与定时器见[单机部署和运维](ops/README.md)。在线查新按源限频，网络异常保留旧档。主动邀约只面向自愿报名且当前可约的账号。用 `scan --online` 可查看各来源状态。
- 在工作目录创建空文件 `STOP` 可以暂停。自战和联赛在完整分片边界检查，计时按局面检查。当前分片、原生调用、网络请求和归档可能晚于时限结束。移开 STOP 后重启同一命令。已封存的分片、发牌和检验额度沿用，拒绝不一致的计划。超时、非法动作和数据不一致会中断，不能删除坏局凑样本量。
- `verify` 用私有账本重放每一局并复算报告。`--refit` 在临时目录重建模型，`--rerun 2` 还会在每个开发和确认批次重跑前两副策略。对无外部训练数据的一轮可以执行 `playlemma_evolution_python -m evolution.replicate --round 2 --groups 6 --deals 1024`。相同编号使用同一份固定审计计划，不消耗发布额度。

## 策略如何变化

每轮以当前主力为基准，保留上一轮研究胜者，固定 deep、Specialist、现任和可用上任为评测对手。研究分支即使没获发布许可，也能作为下一轮研究父版。上轮开发赛的净分和胜率决定下一轮的保护强度、搜索预算和打分参数。在线资料只能匹配预先实现的机制，不能下载运行任意代码或改写阈值。

- 混合自博弈用 pure、strict、主力、父版和 Specialist。每轮可加入不超过 100 局、且不超过计划自战局数 10% 的已授权外部轨迹。授权与发牌登记同时满足才会入选。对手余 2 或 3 张时，从公开动作历史提取 25 维特征。训练时裁判提供真手牌作为正例，对照 15 个相容样本。推理只使用自己一座的公开视角。
- 模型臂采用带正则的条件似然，原版与 Specialist 作为参考。另设移除原版锚点的轻正则对照、打乱历史特征的负对照，必要时加关闭教师或关闭保护的对照。搜索臂让入选动作共用先导样本，再集中剩余搜索给前两名。联合臂同时改变模型与搜索。搜索预算分配、低分差回退和推理时间一起检验。
- 对照和候选在同一批自然牌上换座。开发赛按相对现任的等权净分、胜率、最弱对阵净分依次比较，排除已入选快照和安慰剂。即使开发优势为负，也可做一次限额复验以估计外推表现。该次结果必须独立通过全部标准。开发期可在同副牌内复用相同公开决策，正式赛禁用这个优化。
- 每次最多冻结一个候选。按整副检查两批直面对手的胜率和净分、逐对手非劣和整体净分。默认允许逐对手胜率最多退化 0.5 个百分点、净分最多退化 0.02，整体增益须严格超过 0.001。单侧统计下界需过线。耗时均值须同时不慢于 deep 和 Specialist。默认 P95 / P99 上限 200 / 500 毫秒，每步 5 秒、每座每局 30 秒。样本较小时通常会保留现任。

## 发布与部署

线上 PP45 擂台的定时器启用 `watch --once --auto-promote`。只有最新完整轮次满足全部预设门槛，并通过重新训练核验、逐局复算、分阶段策略抽查和试走，才会自动替换新局主力。进行中的牌局保持原版本。重启会补查已封存但未发布的最新结果，回滚后的报告不能再次晋级。三款教学牌桌仍使用各自固定的陪练。

独立执行 `run` 或 `watch` 默认只评测并归档。可加 `--auto-promote` 直接晋级，或在开始新一轮时指定互斥的 `--auto-stage` 走实验分流。事后也可用 `stage` 启动分流。分流模式下可用 `configure --max-ms … --max-error-rate … --window …` 设置服务上限，默认每阶段至少一天、每已观察速度档 200 个合格样本。未配置服务上限不会扩量。`rollback` 可撤销灰度或退回上任，不清空牌谱。

公网试运行使用 [Nginx 与 systemd](ops/README.md)。应用只监听回环，代理须保留准确的 Host 和 Origin，TLS 和按来源限流由可信入口负责。应用不会信任客户端填写的转发地址。下面另附 Caddy 配置示例，域名须替换成运营方自己的域名。

```sh
playlemma_evolution_python -m evolution serve --port 8787 --origin https://cards.example.org
```

```caddyfile
cards.example.org {
    reverse_proxy 127.0.0.1:8787
}
```

如需主动去已授权的同协议服务打比赛，可执行 `playlemma_evolution_python -m evolution.peer --url https://cards.example.org --games 2`。只接受运营方显式提供的 HTTPS 站点或本机地址。发出临时匿名报名和所选动作，不上传权重，检查每个公开局面的合法性。找不到相容世界就停。远端结果单存于 `peers/`，不进入本机确认、训练或主力发布。未对接其他协议。

私有目录包含 `arena/`、`runtime.sqlite3`、`league.sqlite3`、`history.sqlite3`、`models/`、`rounds/` 和 `radar/`。备份时先暂停调度并停服，整体复制到受控存储。不要把目录挂成静态站点。本期使用本机受信代码、文件权限、进程和 SQLite 事务，尚无多租户隔离、独立硬件验收、长期身份服务、跨机签名发布或数据遗忘保证。已用于训练的数据撤回需另行追踪衍生版本。扩大试运行规模前仍需隔离服务和验收凭据、压测、备份恢复、安全审计及数据保留制度。

## 验证

```sh
playlemma_evolution_python -m unittest discover -s evolution -t .
playlemma_evolution_python -m benchmarks.check_archive --full
node --check evolution/static/arena.js
```
