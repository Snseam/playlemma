# PP45 研究扫描

在仓库根目录用 Python 3.12 运行。首次离线扫描会建立独立档案，适合没有公网的开发机。联网是显式选项。每次调用只处理一次到期任务，定时唤醒交给上层调度器，不安装后台服务。

```sh
python3.12 -B -m evolution.radar --home "$HOME/playlemma-lab"
python3.12 -B -m evolution.radar --home "$HOME/playlemma-lab" --online
python3.12 -B -m unittest evolution.test_radar
```

`scan(home: Path, *, online=False)` 返回可序列化的字典。`added` 和 `total` 按来源版本计数，`eligible` 按允许进入内部试验的卡数计数。一个版本可以生成多张卡。只读的 `cards(home: Path)` 返回全部已归档卡，包含仅供参考的记录。没有档案时返回空列表。SQLite 文件在 `<home>/radar/archive.sqlite3`。

## 每日检查

- 离线种子来自[资料清单](../docs/evolution/sources.md)，另补 [Policy Distillation v1](https://arxiv.org/abs/1511.06295v1)。PerfectPaoCPP 的固定提交生成后验、搜索两张卡。掼蛋重训失败案例用于提出保护原动作的假设。VRPO 所需的训练接口超出本期范围，保留参考卡。
- 联网读取 arXiv Atom API，分别按新发和最近修订排序。GitHub 只读查询跑得快相关仓库、PerfectPaoCPP 的 `src/pdk/pimc_ai.cpp` 提交、标签和 Releases。`model_candidate` 是仓库名或简介提到 AI、模型或相关算法的线索。发现记录的 `pushed:` 时间不能锁定源码，须另核完整提交。许可也按版本核对，旧版 MIT 不外推给新提交。
- 首次只取各源最新一页，每页至多 25 条。后续从最新页回看上次成功时间之前两天，满页仍未覆盖时保存下一页。标签没有可靠时间顺序，只检查第一页。结果按 arXiv 主编号与修订号、DOI 与版本、仓库与提交 SHA 去重。同一键首次归档后不会被后续输入覆盖。持续保留各版本，调用方按卡 ID 关联具体试验。
- `feeds` 逐源返回 `ok`、`pending`、`failed` 或 `deferred`。`watermark`、`next` 是 Unix 秒。正常检查间隔至少 23 小时，方便固定时间每日唤醒。`pending` 时下次调用继续翻页。失败不推进水位，保留页码和上次成功的卡，按 1 分钟至 1 小时指数退避。检查 `errors` 和各源状态后再解释零新增。
- 同一档案内串行访问，arXiv 请求间隔至少 3.2 秒，GitHub 至少 1.1 秒。尊重 Retry-After 和 GitHub 限额重置时间。每次网络读取设置 12 秒套接字超时，拒绝重定向，响应和单个导入文件各限 1,500,000 字节。多个独立档案不共享限流状态，定时联网应只用一个收集目录。

## 本地导入

把 UTF-8 JSON 对象或对象数组放入 `<home>/radar/inbox/*.json`，再调用离线扫描。允许的字段只有 `title`、`url`、`claim`、`version`、`doi`、`code_license`、`weight_license`。前三项必填。arXiv 摘要链接可直接带版本，GitHub 仓库需完整 40 位提交号，可放在提交链接中。DOI 链接须另填版本。下例是用于测试的虚构仓库记录。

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

## 从卡到试验

`eligible=true` 只允许调度器选择内部已有算子。论文只能启发机制。GitHub 来源还须有固定提交和允许识别的代码许可标识。所有卡的 `external_assets_allowed` 均为假，`asset_rejection` 记录外部资产隔离理由。导入者填写许可不会授予使用权。未知代码许可、未锁定的仓库及不支持的算法留在参考区，查看 `rejection` 可知原因。

| 算子 | 可检验的差异 |
|---|---|
| `posterior` | 对手剩两三张时，用公开历史校准相容暗牌，对照打乱历史 |
| `search` | 首批样本共用，再集中搜索排名前二的动作，对照原分配 |
| `distill` | 用内部 Specialist 教师提供软标签，计入重新标注的成本 |
| `guard` | 分差不足时保留原动作，对照关闭保护 |
| `none` | 仅供参考 |

每张卡分列作者说法、规则差异、内部改动、反证、对照、预算建议和停止条件。PP45 两人各 15 张，另有 15 张局外牌。三人 48 张玩法的分布、动作和计分须重新核对。关键词命中只产生假设，实际训练、同牌换座、独立验收和发布由上层负责。扫描器不读盲测数据，不把收录计为复现或晋级。
