<div align="center">

<img src="docs/screenshots/social-preview.png" alt="PlayLemma · 弈算经" width="880">

<h3>三款中文不完全信息棋牌的本机对弈引擎、可复核基准与 132 道教学题库</h3>

<p>
  <a href="https://github.com/Snseam/playlemma/actions/workflows/ci.yml"><img alt="PlayLemma CI" src="https://github.com/Snseam/playlemma/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-3776AB?style=flat&logo=python&logoColor=white">
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/License-Source--Available%20NC-145951?style=flat"></a>
  <a href="https://www.modelscope.cn/models/snseam/PlayLemma-Models"><img alt="ModelScope" src="https://img.shields.io/badge/ModelScope-Models%20%26%20Data-624AFF?style=flat"></a>
  <a href="https://huggingface.co/snseam/PlayLemma-Models"><img alt="Hugging Face" src="https://img.shields.io/badge/Hugging%20Face-Models%20%26%20Data-FFD21E?style=flat"></a>
</p>

<p>
  <strong>中文</strong> ·
  <a href="README_EN.md">English</a> ·
  <a href="#一键启动">快速启动</a> ·
  <a href="#可复核评测成绩">评测成绩</a> ·
  <a href="#三层架构与镜像拉取">镜像资产</a> ·
  <a href="https://github.com/Snseam/playlemma/releases/tag/v1.0.0">Release v1.0.0</a> ·
  <a href="#许可说明与引用">许可说明</a>
</p>

</div>

---

<table>
  <tr>
    <td align="center" width="25%"><h3>0.75 MiB</h3><sub>三款游戏内置核心权重</sub></td>
    <td align="center" width="25%"><h3>41.5 KiB</h3><sub>斗地主 V4.1 纯标准库模型</sub></td>
    <td align="center" width="25%"><h3>~75 µs / 步</h3><sub>掼蛋 V2 单步推理耗时</sub></td>
    <td align="center" width="25%"><h3>132 题 · 2,628 文件</h3><sub>教学题库与 SHA-256 归档</sub></td>
  </tr>
</table>

<p align="center">
  <img src="docs/screenshots/demo.gif" alt="PlayLemma 实机演示：对弈、候选出法分析与教学题库" width="880">
  <br><sub>实机演示：跑得快「分析这一手」→ 掼蛋红桃配牌与让对家接风 → 第 1 题精确有理数判分</sub>
</p>

> [!NOTE]
> **纯本机研究与教学工具**：默认仅监听 `127.0.0.1` 回环地址，**不接入任何线上棋牌平台**，也不包含任何自动化外挂能力。无 GPU 或重型深度学习依赖，克隆即跑。

---

## 三款游戏速览

| 游戏 | 规则标识 | 线上主力引擎 | 运行权重 | 延迟 / 题库 |
| --- | --- | --- | ---: | --- |
| **[跑得快 · PP45](projects/pp45/)** | `qsai2_pp45_v1` | [V12 deep](engines/pp45/) · V11 · 三目标 | `0.71 MiB` | C++17 原生 · [101 题](academy/pp45/) |
| **[斗地主 · DDZ54](projects/doudizhu/)** | `DDZ54-call-v1` | [V4.1 蒸馏+残局](engines/doudizhu/) · V1 | `41.5 KiB` | ~0.92 ms/步 · [18 题](academy/doudizhu/) |
| **[掼蛋 · GD108](projects/guandan/)** | `GD108-v1` | [V2 余牌搜索](engines/guandan/) · V1 | `0 B`（纯搜索） | ~75 µs/步 · [13 题](academy/guandan/) |

---

## 界面一览

<p align="center">
  <img src="docs/screenshots/play-guandan.png" alt="掼蛋 GD108 四人牌桌与配牌让牌分析" width="880">
  <br><sub><strong>掼蛋 · GD108（V2 余牌搜索）</strong>：识别红桃级牌配牌与队友牌权，建议「过牌让对家接风」。右侧分值仅用于本手排序，负分提示炸弹会压过对家。</sub>
</p>

<details>
  <summary><strong>展开查看其余 3 张高清截图（教学题库 · 跑得快 · 斗地主）</strong></summary>
  <br>
  <p align="center">
    <img src="docs/screenshots/academy-pp45.png" alt="跑得快第一课报单决策练习与数学讲解" width="880">
    <br><sub><strong>教学题库 · 132 题</strong>：先选择并写下理由，再核对 16 张相容未见牌的精确有理数讲解（如 <code>145/16</code>）与目标损失。</sub>
  </p>
  <p align="center">
    <img src="docs/screenshots/play-pp45.png" alt="跑得快 PP45 对弈与实时策略分析" width="880">
    <br><sub><strong>跑得快 · PP45（V12 deep）</strong>：在相同暗牌样本上对比各候选的期望净分与先出完率。注：期望净分为负表示当前处于劣势牌面，引擎选取损失最小的防守出法（<code>-3.094</code> 优于 <code>-4.305</code>）。</sub>
  </p>
  <p align="center">
    <img src="docs/screenshots/play-doudizhu.png" alt="斗地主 DDZ54 V4.1 牌桌与候选评估" width="880">
    <br><sub><strong>斗地主 · DDZ54（V4.1 蒸馏与短残局证明）</strong>：41.5 KiB 纯标准库权重，实时展示拆牌手数与结构说明。</sub>
  </p>
</details>

---

## 一键启动

**前置要求**：macOS 或 Linux（Windows 请用 WSL2）、Python 3.12（或 `uv`）；开启跑得快对弈另需 `clang++` 与 `make`。

- **macOS 图形化**：克隆后双击 [manage.command](manage.command)，勾选游戏并点击「一键部署」。
- **命令行启动**：

```sh
git clone --depth 1 https://github.com/Snseam/playlemma.git
cd playlemma
./playlemma doctor pp45 guandan doudizhu --mode full
./playlemma up pp45 guandan doudizhu --mode full
```

打开浏览器访问 **`http://127.0.0.1:8765/`** 即可对弈、逐手复盘与刷题。

- **仅启单游戏**：`./playlemma up pp45 --mode full`
- **纯教学模式（零编译，纯标准库）**：`./playlemma up pp45 guandan doudizhu --mode academy`
- **常用运维**：`./playlemma status` · `./playlemma smoke` · `./playlemma update` · `./playlemma rollback` · `./playlemma down`

详细 HTTP 接口、离线部署包校验与 Docker Compose 见 [services/README.md](services/README.md) 与 [deploy/README.md](deploy/README.md)。

---

## 可复核评测成绩

所有成绩均来自冻结的同牌换座 / 换队协议与 SHA-256 牌谱，**自研引擎对照**与**外部公开强基线离线研究**分开列示。

### 1. 自研与线上引擎冻结对照

| 游戏 | 对阵（候选 vs 对手） | 局数 | 胜率 / 头游率 | 场均净分 / 级分 | 对手类型 |
| --- | --- | ---: | ---: | ---: | --- |
| 跑得快 | `V12 deep` vs `K48` | 12,288 | **52.14%** | **+0.204** | 内部冻结搜索 |
| 跑得快 | `V13 Specialist` vs `V12 deep` | 8,192 | **50.05%** | **+0.013** | 内部同代对照 |
| 斗地主 | `V4.1` vs `V2` | 384 | **73.18%** | **+2.740** | 内部上一代 |
| 斗地主 | `V4.1` vs `RLCard V1` | 384 | **75.00%** | **+1.536** | 外部规则基线 |
| 掼蛋 | `V2` vs `V1` | 520 | **63.65%** | **+0.777** | 内部上一代 |
| 掼蛋 | `V2` vs `reserve` | 520 | **76.73%** | **+1.431** | 独立规则基线 |
| 掼蛋 | `V3` *(离线)* vs `V2` | 520 | **52.31%** | **+0.135** | 内部当前线上 |
| 掼蛋 | `V5` *(离线)* vs `AI7` | 1,040 | **53.27%** | **+0.188** | 外部启发式 |

### 2. 外部公开强基线离线研究

> [!NOTE]
> 以下为离线研究对照记录。第三方权重（DouZero / ResNet / PerfectDou / FPDou / HyperDou / DanZero / DanLM / Kuapao）**绝不随 PlayLemma 任何仓库分发**，需由研究脚本自行从上游下载至被 Git 忽略的 `cache/` 目录。

| 游戏 | 离线研究版本 vs 外部基线 | 局数 | 胜率 / 头游率 | 场均净分 / 级分 |
| --- | --- | ---: | ---: | ---: |
| 斗地主 | `V6` vs DouZero ADP | 1,536 | **57.23%** | **+0.277** |
| 斗地主 | `V6` vs DouZero WP | 1,536 | **52.47%** | **+0.344** |
| 斗地主 | `V8.1` vs DouZero ResNet | 8,192 | **51.84%** | **+0.174** |
| 斗地主 | `V8.1` vs PerfectDou | 2,048 | **56.88%** | **+0.440** |
| 斗地主 | `V8.1` vs FPDou (Score) | 2,048 | **53.66%** | **+0.245** |
| 斗地主 | `V8.1` vs FPDou (WP) | 4,096 | **52.32%** | **+0.438** |
| 掼蛋 | `V5` *(纯自研)* vs DanZero | 520 | 35.38% | −0.910 |
| 掼蛋 | `V5` *(纯自研)* vs DanLM | 208 | 28.37% | −1.452 |

### 3. 精确证明与残局审计

- **跑得快**：**28 份**小牌堆精确均衡证书、**15,360 局**配对起手对照与 **2,628 文件**完整 SHA-256 归档。
- **斗地主**：**26 个**合作残局最优回应检验（`V6` 与合作求解器误差均为 0）。
- **掼蛋**：**317 个**共同残局（224 两人 + 93 三人）逐手保底级分核查，`V5` 次优次数 **`0 / 317`**。

<details>
  <summary><strong>展开查看口径与名词说明（K48 / reserve / V2 / 分值单位）</strong></summary>
  <br>
  <ul>
    <li><strong><code>K48</code></strong>：PP45 冻结的 48 组暗牌采样搜索参照基线；<strong><code>reserve</code></strong>：掼蛋独立编写的规则基线（不共享 V1/V2 评分器）；<strong><code>V2</code></strong>：对应游戏的上一代自研版本。</li>
    <li><strong>跑得快净分</strong>：含剩牌张数、有效炸弹（+10 分）与全关结算。</li>
    <li><strong>斗地主全队净分</strong>：地主一人或两名农民合计得分，含叫分、炸弹、王炸与春天翻倍。</li>
    <li><strong>掼蛋净级分</strong>：单副升降级分（双下 / 单下 / 保级对应 <code>±3 / ±2 / ±1</code>）。</li>
  </ul>
</details>

---

## 三层架构与镜像拉取

```mermaid
flowchart LR
  GH["GitHub 主仓<br/>源码 · 0.75 MiB 核心权重 · 132 题"]
  F["scripts/fetch_assets.py<br/>纯标准库 · SHA-256 校验"]
  M["PlayLemma-Models<br/>134 研究检查点 · 34.62 MiB"]
  B["PlayLemma-Benchmarks<br/>5 个 .tar.gz 归档 · 预览分片"]
  M -->|"ModelScope / HF"| F
  B -->|"ModelScope / HF"| F
  F -->|"按需恢复至原相对路径"| GH
```

| 仓库层级 | 内容与体积 | 访问入口 |
| --- | --- | --- |
| **GitHub 主仓** | 源码、0.75 MiB 核心权重、132 题与一键部署 | [主仓](https://github.com/Snseam/playlemma) · [v1.0.0](https://github.com/Snseam/playlemma/releases/tag/v1.0.0) |
| **PlayLemma-Models** | 134 个研究检查点（34.62 MiB）+ 8 份运行权重 | [魔搭](https://www.modelscope.cn/models/snseam/PlayLemma-Models) · [HF](https://huggingface.co/snseam/PlayLemma-Models) |
| **PlayLemma-Benchmarks** | 5 个 `.tar.gz` 归档（122 MiB / 8,192 文件）+ 预览分片 | [魔搭](https://www.modelscope.cn/datasets/snseam/PlayLemma-Benchmarks) · [HF](https://huggingface.co/datasets/snseam/PlayLemma-Benchmarks) |

```sh
# 查看分组与下载体积
python3 scripts/fetch_assets.py list

# 从魔搭（国内推荐）恢复 PP45 完整归档（恢复后可跑 check_archive.py --full）
python3 scripts/fetch_assets.py fetch --mirror modelscope --group pp45-models --group pp45-archive

# 或从 Hugging Face 拉取全部研究权重与牌谱
python3 scripts/fetch_assets.py fetch --mirror hf --group all

# 校验本地已恢复资产
python3 scripts/fetch_assets.py status
```

---

## 本地复核与研究导览

```sh
python3 -B benchmarks/check_archive.py --core
make test-services PYTHON=python3
make test PYTHON=python3
make goals PYTHON=python3
make stage1 PYTHON=python3
```

> 拉取 `pp45-models` + `pp45-archive` 后可跑 `benchmarks/check_archive.py --full`（2,628 文件）与 `make audit`；拉取 `guandan-benchmarks` + `doudizhu-benchmarks` 后可跑 `make check-games`；完整 65 项 `evolution` 单测另需 `pp45-v14` 与 `pp45-league`。

| 研究主题 | 文档与代码入口 |
| --- | --- |
| **持续学习与擂台平台** | [evolution/README.md](evolution/README.md) · [演化架构设计](docs/evolution/README.md) · [三轮复训报告](benchmarks/pp45_evolution/README.md) |
| **地区规则快适** | [docs/rule-variants.md](docs/rule-variants.md)（HyperNetwork 参数生成 → 自对弈 → KL 约束 RL） |
| **跑得快（PP45）** | [第一阶段报告](benchmarks/stage1/) · [小牌堆均衡](research/pp45/) · [V12/V13/V14 诊断](projects/pp45/phase2_reports/) |
| **斗地主（DDZ54）** | [数学推导与残局](research/doudizhu/) · [V1–V8 换边评测](benchmarks/doudizhu/) |
| **掼蛋（GD108）** | [残局均衡证明](research/guandan/) · [V2–V9 评测与外部对照](benchmarks/guandan/) |
| **教学方法论** | [G 教授（Prof. G）教学设计](prof-g/) · [132 道题库目录](academy/README.md) |

---

## 许可说明与引用

> [!IMPORTANT]
> PlayLemma 的源码、权重、题库与牌谱公开可查看、可下载，采用自定义的 **[PlayLemma Non-Commercial + No-Claude License 1.0](LICENSE)**。本协议为**源码可见（Source-Available）协议，不是 OSI 认可的开源协议**。个人学习、学术研究、非营利教学与非商业评测可免费使用；任何商业用途需事先书面授权，且协议排除 Anthropic 及其关联方。第三方依赖与上游边界见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

如需在非商业研究或教学中引用，见 [CITATION.cff](CITATION.cff)：

```bibtex
@software{playlemma2026,
  title  = {PlayLemma: Imperfect-Information Card Game AI, Auditable Benchmarks, and Local Teaching Suite},
  author = {Snseam},
  year   = {2026},
  url    = {https://github.com/Snseam/playlemma}
}
```
