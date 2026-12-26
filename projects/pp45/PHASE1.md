# PP45 · 跑得快 Codex 对弈实验室

以用户提供的 PP 双人 15 张规则为准。先看 [332 局离线复盘](reports/replay.html)，再读 [一期实测](reports/RESULTS.md) 和 [数学推导及训练路线](reports/MATH.md)。建议从第 51041 副开始，按“原座”和“换座”比较同一手牌。浏览器直接打开 HTML 即可，不需要启动服务。

**本期建议保留 v2。** 同一 Sol 模型对原版的独立验证为 45 胜 19 负，场均净得 4.28 分。跨模型复验证据不足。所有主动选择均由 Codex CLI 完成，Python 负责裁判、推演、复盘和检验。v0 可用于只给原始局面与合法选项的测试。未训练或下载任何模型权重。

## 离线复查

从解压后的 pp45-lab 目录执行。代码仅依赖 Python 标准库，要求 3.10 及以上，本次使用 3.14.7。若跨版本随机序列或对象表示有变化，请用这一实测版本复核。以下命令都不调用模型。

```sh
python3 -B -m pp45.verify --fast
python3 -B -m pp45.verify
python3 -B -m pp45.review
python3 -B -m pp45.review experiments/holdout --seed 51041
python3 -B -m pp45.review experiments/holdout --seed 51041 --leg 2 --ply 1 --top 8
```

- 两种 verify 都跑单元测试、校验策略文件及试验计划、逐步重放、核对结构化选择、统计和残局。完整模式还按可见信息重算对局中的每个模型提示和估分，运行时间较长。[检查记录](reports/checks.json) 中的 replication_positive_interval 为 false，表示跨型号复验未达门槛，复核程序成功再现了这一结果。
- review 不加参数展示报单炸弹题。加目录和牌号查看两局。leg 1 表示原座，2 表示换座。ply 从 1 开始，过牌也算一步。命令行指定手次会用 v2 事后重算，网页则显示当时输入中的实际字段。
- 对单个实验可运行 `python3 -B -m pp45.audit experiments/holdout`。对单独的报单题运行 `python3 -B -m pp45.endings experiments/endings`。重新生成七组内置比赛的 HTML 用 `python3 -B -m pp45.publish`。

## 开新比赛

需本机已登录的 Codex CLI 具备对应模型访问权限。以下示例发出真实请求并计入现有账户用量，建议先用少量牌。数据写入新目录，保留已有实验。

```sh
python3 -B -m pp45.arena experiments/new-run luna/v0 sol/v0 astra/v0 --seed 140001 --deals 2 --batch 6 --workers 2
python3 -B -m pp45.audit experiments/new-run
python3 -B -m pp45.metrics experiments/new-run --write
python3 -B -m pp45.review experiments/new-run --seed 140001
```

每两名选手使用独立的连续种子区间。每副发牌后固定先手，交换座位打两局。上面三名选手各打两副对手牌组，每对对手 2 副，共 12 局。只测同一模型的两版策略可用下面命令。

```sh
python3 -B -m pp45.arena experiments/new-ab sol/v2 sol/v0 --seed 150001 --deals 4 --batch 8 --workers 2
```

- 选手格式为 型号/策略/推理预算。型号支持 luna、sol、astra，策略为 v0、v1、v2。推理预算可省略，默认 low，也允许 medium 或 high，实际可用性取决于模型。原实验全部采用 low。
- 同一批最多传入 batch 个不同牌局，每次调用独立，限制同一副的不同视角进入同一提示。workers 为最大并发请求数。只有唯一合法动作时由裁判执行。输出缺失、非法或包含工具行动将拒收。调用层最多重试两次，失败退出，保留已保存的批次。
- 相同参数、目录和 CLI 版本可复用缓存，改变参数或需要完全独立重跑时使用新目录。真实模型重新推理不保证逐字或逐步复现。离线重放使用已有回复。新目录不自动写入内置报告。
- 每个 calls 文件保存当前可见题目、原始选择、模型名、匿名批次编号、耗时和 token 统计。games 保存复盘所需的双方牌谱。只将模拟局面发给 Codex。对外分享时宜仅使用离线复盘页，本仓库保留牌局记录，用一一对应的匿名编号替换了原会话标识。

## 目录和实验

| 目录 | 含义 | 起始种子 | 每对副数 | 局数 |
|---|---|---:|---:|---:|
| experiments/tiers | 原版三型号循环赛 | 14021 | 4 | 24 |
| experiments/improvement | Sol v1 对 v0 | 21001 | 12 | 24 |
| experiments/rollout | Sol v2 对 v1 | 32001 | 18 | 36 |
| experiments/holdout | Sol v2 对 v0，主验证 | 51041 | 32 | 64 |
| experiments/transfer | Sol v2 对 Astra v0 | 63051 | 16 | 32 |
| experiments/league | 三型号同用 v2 循环赛 | 92001 | 12 | 72 |
| experiments/replication | Luna v2 对 Astra v0 | 105001 | 40 | 80 |
| experiments/endings | 另列 32 个有解局面和 1 个构造题 | 80001 起筛选 | 每版 33 题 | 不计整局 |

pp45/engine.py 负责裁判，player.py 和 arena.py 运行 Codex。belief.py、features.py、forecast.py、oracle.py 实现概率、拆牌、推演与报单精算。audit.py、metrics.py、verify.py 复核数据。review.py、publish.py、viewer.html 提供命令行与网页复盘。tests 包含判型、计分、概率、信息隔离、精算、推演和防篡改检查。

## 规则边界

[附件正文和表格摘录](reports/rules.txt) 来自 qsai2_pp45_v1。保留原文的适用范围残句。使用点数元组，T 代表 10，花色不比大小。A 和 2 的比较点数为 14、16，实体牌码 3、8 不参与大小比较。

附件未给出所有裁判实现细节。本期假设能压就必须压，包含只有炸弹可用的情况。报单最大单牌限制同时用于领出与跟牌。带牌允许在主体以外重复点数，主体的第四张不作自身带牌。末手少带时仍按主体及同型等长跟牌，最后一手纯炸直接生效。未与真实平台裁判逐项对照。项目用于本地模拟对战和复盘教学，没有接入手机或第三方牌局。
