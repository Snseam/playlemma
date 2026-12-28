# 跑得快与掼蛋研究扫描

在仓库根目录用 Python 3.12 运行。首次离线扫描会建立独立档案，适合没有公网的开发机。联网是显式选项。每次调用只处理一次到期任务，定时唤醒交给上层调度器，不安装后台服务。

```sh
python3.12 -B -m evolution.radar --home "$HOME/playlemma-lab"
python3.12 -B -m evolution.radar --home "$HOME/playlemma-lab" --online
python3.12 -B -m evolution.radar --home "$HOME/playlemma-lab" --game guandan
python3.12 -B -m unittest evolution.test_radar
```

`scan(home: Path, *, online=False, game="pp45")` 返回可序列化的字典。`added` 和 `total` 按来源版本计数，`eligible` 按允许进入内部试验的卡数计数。一个版本可以生成多张卡。只读的 `cards(home: Path, *, game="pp45")` 返回全部已归档卡，包含仅供参考的记录。没有档案时返回空列表。默认保留 PP45 的目录、卡 ID 和返回字段。每款游戏的目录内分别保存 `archive.sqlite3`、`inbox/` 和各源的检查进度。

| `game` | 规则 | 档案目录 |
|---|---|---|
| `pp45` | `qsai2_pp45_v1` | `<home>/radar/` |
| `guandan` | `GD108-v1` | `<home>/radar/guandan/` |
| `doudizhu` | `DDZ54-call-v1` | `<home>/radar/doudizhu/` |

传入的是该游戏自己的工作目录。斗地主检查相关论文、仓库以及 kwai/DouZero、AtaraxosAI/doudizhu 的提交、标签和发布记录。只采用本地预定义的动作价值、拆牌、配合和保护四组假设。外部文字和链接不改变程序与权重。

## 掼蛋调度接入

```python
from evolution import radar

result = radar.scan(home, online=False, game="guandan")
summary = result["summary"]
candidates = [(card["id"], card["knob"]) for card in result["cards"] if card["eligible"]]
archived = radar.cards(home, game="guandan")
```

对外汇总只取 `summary`。其中 `game`、`rules` 标明口径，`added`、`total` 统计来源版本，`cards`、`eligible`、`errors` 是卡数、可选卡数、错误数，`knobs` 按固定算子统计可选卡数。重复扫描时，只有 `added` 表示本次新增。完整结果中的 `cards` 保留原始来源、标题和说明，`errors` 可能含本地文件名，均留在私有目录。调度器只取已实现且允许的算子，不能从卡片正文读取参数。

掼蛋按[本地规则](../projects/guandan/README.md)和[单副评测](../benchmarks/guandan/README.md)设计。四人固定对家组队，每人 27 张，只看本座手牌及公开信息。独立单副无贡牌，同牌、同级牌、同先手换队。按整副分别统计头游率和队伍净级分，不重复加算搭档分数。跨副升级或打过 A 需要另行评测。

| 可选算子 | 论文线索 | 本地可验证的差异 |
|---|---|---|
| `value` | [DanZero v1](https://arxiv.org/abs/2210.17087v1) | 用自生成单副的净级分拟合动作价值，对照只学头游胜负 |
| `search` | [DanZero+ v1](https://arxiv.org/abs/2312.02561v1) | 按内部策略排序分配搜索预算，保留父版动作 |
| `structure` | [CardKS v1](https://arxiv.org/abs/2612.18124v1) | 按本地配牌和炸弹规则评估余牌组合，对照屏蔽结构分 |
| `partner` | [OpenGuanDan v1](https://arxiv.org/abs/2602.00676v1) | 按公开余牌数和牌权考虑让牌、接风与接管，另换搭档复查 |
| `posterior` | [掼蛋中的心智推断 v1](https://arxiv.org/abs/2408.02559v1) | 按公开历史给相容暗牌加权，对照均匀分配和打乱历史 |
| `guard` | [预测与优化差距 v1](https://arxiv.org/abs/2610.29411v1) | 改选证据不足时保留原动作，等预算关闭保护并复训 |

离线清单依据[掼蛋研究记录](../research/guandan/frontier.md)、本地缓存的论文摘要和仓库文件树。首次空目录扫描含 6 张论文假设卡和 4 张仅供参考的项目卡。论文不授予项目代码、数据或权重使用权。外部项目使用独立提交核验，搜索或导入的许可标识仅为线索。

| 跟踪项目 | 离线证据和适配限制 |
|---|---|
| [DanZero / DanZero+](https://github.com/submit-paper/Danzero_plus/tree/e2b900b01096e0743de945f9963df35cd544f36d) | 测试目录的 DanZero 曾核对特征。所查文件树未见许可文件，不能外推到 DanZero+ 的训练或权重授权。 |
| [DanLM](https://github.com/dashidhy/DanLM/blob/88a9f0e2c6104bc5be54ca04f8b5d64959e7d2c6/LICENSE) | 缓存许可正文与[摘要清单](../benchmarks/guandan/frontier/external.py)一致。第 10 节限非商业用途，商业使用需事先书面许可。上游部分样例允许单张红桃级牌另报点数，本地只能按级牌单出。 |
| [CardKS](https://github.com/Calix-L/CardKS/tree/7085a424cc46104aedc6468bb93a8661e6ac8b40) 和 [DanKS](https://github.com/Calix-L/DanKS/tree/2f529ccfd6283a8007cd4ec19aa9563b4de4b35b) | 文件树含多份许可，未逐项取得正文，许可记为 `unknown`。重建本地合法组合，隔离专家数据、代码与权重。 |
| [OpenGuanDan](https://github.com/GameAI-NJUPT/OpenGuanDan) | 论文给出平台地址。离线清单未锁定平台提交，只在论文卡附项目链接，保留多副赛规则差异。 |

## 每日检查

- PP45 离线种子来自[资料清单](../docs/evolution/sources.md)，另补 [Policy Distillation v1](https://arxiv.org/abs/1511.06295v1)。PerfectPaoCPP 的固定提交生成后验、搜索两张卡。掼蛋重训失败案例用于提出保护原动作的假设。VRPO 所需的训练接口超出本期范围，保留参考卡。
- 三款游戏都可显式用 `--online` 查询 arXiv Atom API，分别按新发和最近修订排序。PP45 在 GitHub 只读查询跑得快相关仓库、PerfectPaoCPP 的 `src/pdk/pimc_ai.cpp` 提交、标签和 Releases。掼蛋另查相关仓库和上表 5 个项目的提交、标签、Releases，每次最多 18 页，禁止跟随搜索结果增加查询地址。`model_candidate` 是仓库名或简介提到 AI、模型或相关算法的线索。发现记录的 `pushed:` 时间不能锁定源码，须另核完整提交。许可也按版本核对，旧版 MIT 不外推给新提交。
- 首次只取各源最新一页，每页至多 25 条。后续从最新页回看上次成功时间之前两天，满页仍未覆盖时保存下一页。标签没有可靠时间顺序，只检查第一页。结果按 arXiv 主编号与修订号、DOI 与版本、仓库与提交 SHA 去重。同一键首次归档后不会被后续输入覆盖。持续保留各版本，调用方按卡 ID 关联具体试验。
- `feeds` 逐源返回 `ok`、`pending`、`failed` 或 `deferred`。`watermark`、`next` 是 Unix 秒。正常检查间隔至少 23 小时，方便固定时间每日唤醒。`pending` 时下次调用继续翻页。失败不推进水位，保留页码和上次成功的卡，按 1 分钟至 1 小时指数退避。检查 `errors` 和各源状态后再解释零新增。
- 同一档案内串行访问，arXiv 请求间隔至少 3.2 秒，GitHub 至少 1.1 秒。尊重 Retry-After 和 GitHub 限额重置时间。每次网络读取设置 12 秒套接字超时，拒绝重定向，响应和单个导入文件各限 1,500,000 字节。独立档案不共享限流状态，定时联网时每款游戏只用一个收集目录，跨游戏错峰调用。

## 本地导入

把 UTF-8 JSON 对象或对象数组放入对应游戏档案目录的 `inbox/*.json`，再调用离线扫描。允许的字段只有 `title`、`url`、`claim`、`version`、`doi`、`code_license`、`weight_license`。前三项必填。arXiv 摘要链接可直接带版本，GitHub 仓库需完整 40 位提交号，可放在提交链接中。DOI 链接须另填版本。下例是用于测试的虚构仓库记录。

```json
{
  "title": "三人 48 张跑得快的 MCTS",
  "url": "https://github.com/example/paodekuai",
  "version": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
  "claim": "作者称分配更多搜索给难分的动作可减少误判。",
  "code_license": "MIT",
  "weight_license": "unknown"
}
```

重复扫描保留原文件。坏条目按文件和序号记入 `errors`，同批有效条目继续导入。导入链接只作为标识，不请求其内容。外部标题、简介和提交说明都是不可信文本，展示时按纯文本处理，禁止拼成命令或训练参数。收集器只访问固定 API，不读私有令牌，不执行第三方代码，不下载模型、附件或论文 PDF。

## 资产隔离与 PP45 算子

`eligible=true` 只允许调度器选择内部已有算子。论文只能启发机制。GitHub 来源还须有固定提交和允许识别的代码许可标识。所有卡的 `external_assets_allowed` 均为假，`asset_rejection` 记录外部资产隔离理由。导入者填写许可不会授予使用权。未知代码许可、未锁定的仓库及不支持的算法留在参考区，查看 `rejection` 可知原因。

| 算子 | 可检验的差异 |
|---|---|
| `posterior` | 对手剩两三张时，用公开历史校准相容暗牌，对照打乱历史 |
| `search` | 首批样本共用，再集中搜索排名前二的动作，对照原分配 |
| `distill` | 用内部 Specialist 教师提供软标签，计入重新标注的成本 |
| `guard` | 分差不足时保留原动作，对照关闭保护 |
| `none` | 仅供参考 |

每张卡分列作者说法、规则差异、内部改动、反证、对照、预算建议和停止条件。PP45 两人各 15 张，另有 15 张局外牌。三人 48 张玩法的分布、动作和计分须重新核对。关键词命中只产生假设，实际训练、同牌换座、独立验收和发布由上层负责。扫描器不读盲测数据，不把收录计为复现或晋级。
