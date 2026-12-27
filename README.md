# PlayLemma · 弈算经

<p align="center">
  <strong>Master the game. Understand every move.</strong><br>
  精通博弈，知其所以然。
</p>

<p align="center">
  <a href="README.md"><strong>中文</strong></a> ·
  <a href="README_EN.md">English</a> ·
  <a href="https://github.com/Snseam/playlemma/releases/tag/v1.0.0">Release v1.0.0</a> ·
  <a href="LICENSE">License (Source-Available NC)</a> ·
  <a href="THIRD_PARTY_NOTICES.md">Third-Party Notices</a> ·
  <a href="CITATION.cff">Cite</a>
</p>

<p align="center">
  <a href="https://github.com/Snseam/playlemma/actions/workflows/ci.yml"><img alt="PlayLemma CI" src="https://github.com/Snseam/playlemma/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white">
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/License-Source--Available%20NC-145951"></a>
  <a href="https://www.modelscope.cn/models/snseam/PlayLemma-Models"><img alt="ModelScope" src="https://img.shields.io/badge/ModelScope-Models%20%26%20Benchmarks-624AFF"></a>
  <a href="https://huggingface.co/snseam/PlayLemma-Models"><img alt="Hugging Face" src="https://img.shields.io/badge/Hugging%20Face-Models%20%26%20Benchmarks-FFD21E"></a>
</p>

**PlayLemma（弈算经）** 是一个面向中文不完全信息棋牌的**本机研究与教学工程**，覆盖 **跑得快（PP45）**、**斗地主（DDZ54）**、**掼蛋（GD108）** 三款游戏：

- **极致轻量、克隆即跑**：主仓内置三款游戏线上运行所需的全部 **0.75 MiB** 核心权重（8 个文件），其中斗地主 `V4.1` 仅 **41.5 KiB** 纯 Python 标准库、掼蛋 `V2` 单步约 **75 µs**，无需 GPU 或重型深度学习框架，一键启动本机 Web 牌桌、逐手复盘与 **132 道**决策题库。
- **可离线逐字节复核**：所有结论均对应冻结协议、牌谱与 SHA-256 清单（含 **28 份**小残局精确均衡证书、**15,360 局**起手对照与 **2,628 文件**历史归档）。
- **纯本机研究与教学工具**：默认仅监听 `127.0.0.1`，**不接入任何线上棋牌平台**，也不包含任何自动化外挂能力。

---

## 实机演示与界面预览

<p align="center">
  <img src="docs/screenshots/demo.gif" alt="PlayLemma 本机对弈、候选出法分析与教学题库演示" width="920">
  <br><sub>实机操作流：跑得快「分析这一手」→ 掼蛋红桃配牌与让对家接风 → 第 1 题数学讲解与判分</sub>
</p>

<p align="center">
  <img src="docs/screenshots/play-guandan.png" alt="掼蛋 GD108 四人牌桌与配牌让牌分析" width="920">
  <br><sub><strong>掼蛋 · GD108（V2 余牌搜索）</strong>：识别红桃级牌配牌与队友牌权，建议「过牌让对家接风」。注：右侧分值仅用于本手候选排序，负分提示炸弹会压过对家。</sub>
</p>

<details>
  <summary><strong>展开查看其余 3 张高清界面截图（跑得快 / 斗地主 / 132 道教学题库）</strong></summary>
  <br>
  <p align="center">
    <img src="docs/screenshots/academy-pp45.png" alt="跑得快第一课报单决策练习与数学讲解" width="920">
    <br><sub><strong>教学题库 · 132 题</strong>：先选择并记录理由，再对照 16 张相容未见牌的精确有理数讲解（如 <code>145/16</code>）与目标损失。</sub>
  </p>
  <p align="center">
    <img src="docs/screenshots/play-pp45.png" alt="跑得快 PP45 对弈与实时策略分析" width="920">
    <br><sub><strong>跑得快 · PP45（V12 deep）</strong>：在相同相容暗牌样本上对比各候选的期望净分与先出完率。注：图中期望净分为负表示当前处于劣势牌面，策略优先选择损失最小的防守出法（<code>-3.094</code> 优于 <code>-4.305</code>）。</sub>
  </p>
  <p align="center">
    <img src="docs/screenshots/play-doudizhu.png" alt="斗地主 DDZ54 V4.1 牌桌与候选评估" width="920">
    <br><sub><strong>斗地主 · DDZ54（V4.1 蒸馏与短残局证明）</strong>：41.5 KiB 纯标准库权重，实时展示拆牌手数与结构说明。</sub>
  </p>
</details>

---

## 三款游戏核心实力与复核规模

以下均为仓库内可独立复核的冻结对照结果，**内部自研对照**与**外部公开基线**分栏列示：

| 游戏与规则 | 线上默认引擎与体积 / 耗时 | 内部自研对照（冻结同牌换座/换队） | 外部公开基线（离线研究，不随仓分发权重） | 数学证明与题库 |
| --- | --- | --- | --- | --- |
| **[跑得快 · PP45](projects/pp45/)**<br>`qsai2_pp45_v1` | [V12 deep / V11 / 三目标](engines/pp45/)<br>0.71 MiB（7 文件）· C++17 原生推理 | `V12 deep` 对冻结搜索基线 `K48`：**52.14%** 胜率 / **+0.204** 净分（12,288 局）；<br>`V13 Specialist` 对 `deep`：**50.05%** / **+0.013**（8,192 局） | 早期阶段参考 Kuapao 作离线基线与部分模仿信号；线上运行权重不含任何 Kuapao 权重 | **28 份**精确均衡证书、**15,360 局**起手对照、[101 题](academy/pp45/) |
| **[斗地主 · DDZ54](projects/doudizhu/)**<br>`DDZ54-call-v1` | [V4.1 蒸馏+残局 / V1 快速](engines/doudizhu/)<br>**41.5 KiB** 纯标准库 · ~0.92 ms/步 | `V4.1` 对自研上一代 `V2`：**73.18%** 胜局积分率 / **+2.740** 全队净分（384 局整队换边） | `V4.1` 对 RLCard 规则 V1 适配版：**75.00% / +1.536**；<br>离线 `V6` 对 DouZero ADP **57.23% / +0.277**、对 WP **52.47% / +0.344**；<br>离线 `V8.1`（16,384 局）对 ResNet / PerfectDou / FPDou(Score/WP) 分别 **51.84% / 56.88% / 53.66% / 52.32%** | 26 个合作残局均衡检验、[18 题](academy/doudizhu/) |
| **[掼蛋 · GD108](projects/guandan/)**<br>`GD108-v1` | [V2 余牌搜索 / V1 快速](engines/guandan/)<br>0 B（纯规则+搜索）· ~75 µs/步 | `V2` 对 `V1`：**63.65%** 头游率 / **+0.777** 净级分（520 局）；<br>`V2` 对独立规则基线 `reserve`：**76.73% / +1.431**；<br>离线 `V3` 对 `V2`：**+0.135** 级分（~100 µs/步） | 离线 `V5` 在 5,980 局与 317 共同残局中超过 V4 与 AI7，仍落后于 DanZero 与 DanLM（独立列报，网页端保留 `V2`） | 317 残局逐手最优性核查、[13 题](academy/guandan/) |

> **口径与名词说明**：
> - **`K48`**：PP45 冻结的 48 组暗牌采样搜索参照基线；**`reserve`**：掼蛋独立编写的规则基线（不共享 V1/V2 评分器）；**`V2`**：各游戏对应的上一代自研版本。
> - **分值单位**：跑得快净分含剩牌张数与有效炸弹（+10 分）及全关结算；斗地主全队净分为地主一人或两名农民合计得分（含叫分、炸弹、王炸与春天翻倍）；掼蛋净级分为单副升降级分（双下/单下/保级对应 `±3 / ±2 / ±1`）。
> - 第三方外部权重（DouZero / ResNet / PerfectDou / FPDou / HyperDou / DanZero / DanLM / Kuapao 等）**绝不随 PlayLemma 任何仓库分发**，离线研究脚本均从上游自行拉取至被 Git 忽略的 `cache/` 目录。

---

## 一键启动（本机私用）

**系统要求**：macOS 或 Linux（Windows 请使用 WSL2），Python 3.12（或 `uv`）；启用跑得快对弈另需 `clang++` 和 `make`。主仓已内置全部 **0.75 MiB** 线上运行核心权重与 132 道题库，克隆后即可直接启动：

- **macOS 图形化入口**：双击 [manage.command](manage.command)，勾选游戏，点击「一键部署」。
- **命令行入口**：

```sh
git clone --depth 1 https://github.com/Snseam/playlemma.git
cd playlemma
./playlemma doctor pp45 guandan doudizhu --mode full
./playlemma up pp45 guandan doudizhu --mode full
./playlemma status
./playlemma smoke
```

启动后访问 `http://127.0.0.1:8765/` 即可体验三款游戏的对弈、逐手复盘与分层练习。

- 仅启用某一款：`./playlemma up pp45 --mode full`
- 仅教学（纯标准库，无需编译）：`./playlemma up pp45 guandan doudizhu --mode academy`
- 升级、回滚与停服保数据：`./playlemma update` / `./playlemma rollback` / `./playlemma down`
- **安全边界**：服务默认仅监听 `127.0.0.1` 回环地址、按浏览器 Cookie 隔离本地记录，未包含账号鉴权，请勿直接暴露至公网。

详细接口、离线发布包校验与 Docker Compose 说明见 [services/README.md](services/README.md) 和 [deploy/README.md](deploy/README.md)。

---

## 仓库分层与模型 / 实验数据拉取

为保持 GitHub 主仓轻量（浅克隆约 7 MiB 传输、检出约 21 MiB），PlayLemma 将资产按用途拆分为三层并同步镜像在**魔搭 ModelScope** 与 **Hugging Face**：

| 仓库 | 内容 | 访问地址 |
| --- | --- | --- |
| **GitHub 主仓** | 全部源码、0.75 MiB 核心运行权重（8 文件）、132 道题库、部署器、测试与文档 | [Snseam/playlemma](https://github.com/Snseam/playlemma) · [Release v1.0.0](https://github.com/Snseam/playlemma/releases/tag/v1.0.0) |
| **PlayLemma-Models** | 134 个自研研究与历史检查点（34.62 MiB）及 8 个线上权重镜像 | [魔搭 ModelScope](https://www.modelscope.cn/models/snseam/PlayLemma-Models) · [Hugging Face](https://huggingface.co/snseam/PlayLemma-Models) |
| **PlayLemma-Benchmarks** | 5 个确定性 `.tar.gz` 实验归档（122.09 MiB 压缩 / 392.23 MiB 解压，8,192 文件）+ 可在线预览的 `samples/*.jsonl` | [魔搭 ModelScope](https://www.modelscope.cn/datasets/snseam/PlayLemma-Benchmarks) · [Hugging Face](https://huggingface.co/datasets/snseam/PlayLemma-Benchmarks) |

如需复现完整离线评测或加载研究检查点，可使用内置纯标准库脚本按需拉取（自动适配魔搭 `master` / HF `main` 分支并逐项校验 SHA-256）：

```sh
# 查看可拉取分组与下载体积
python3 scripts/fetch_assets.py list

# 从魔搭（国内推荐）恢复 PP45 完整归档（恢复后可跑 check_archive.py --full）
python3 scripts/fetch_assets.py fetch --mirror modelscope --group pp45-models --group pp45-archive

# 或从 Hugging Face 拉取全部研究权重与实验牌谱
python3 scripts/fetch_assets.py fetch --mirror hf --group all

# 校验本地已恢复资产
python3 scripts/fetch_assets.py status
```

---

## 本地开发与复核

若已安装 `uv`，可用 `PY="$(uv python find 3.12)"` 获取 Python 3.12 解释器；若本机已有 Python 3.12 环境，直接用 `python3` 即可：

```sh
python3 -B benchmarks/check_archive.py --core
make test-services PYTHON=python3
make test PYTHON=python3
make goals PYTHON=python3
make stage1 PYTHON=python3
```

恢复 `pp45-models` 与 `pp45-archive` 后，可运行 `python3 -B benchmarks/check_archive.py --full` 与 `make audit PYTHON=python3` 复核全部 2,628 个 PP45 历史归档文件；恢复 `guandan-benchmarks` 与 `doudizhu-benchmarks` 后，可运行 `make check-games PYTHON=python3` 复核掼蛋与斗地主全部冻结牌谱；完整运行 `evolution` 全部 65 项单测另需恢复 `pp45-v14` 与 `pp45-league`。

---

## 研究脉络导览

- [持续学习与擂台平台](evolution/README.md) · [演化架构设计](docs/evolution/README.md) · [三轮实测复训](benchmarks/pp45_evolution/README.md)
- [地区规则快适架构与实测](docs/rule-variants.md)（HyperNetwork 参数生成 → 自对弈 → KL 约束强化学习）
- [跑得快第一阶段报告](benchmarks/stage1/) · [小牌堆均衡](research/pp45/) · [V12/V13/V14 诊断报告](projects/pp45/phase2_reports/)
- [斗地主数学研究与 V4–V8 评测](research/doudizhu/) · [benchmarks/doudizhu/](benchmarks/doudizhu/)
- [掼蛋残局均衡证明与 V2–V9 评测](research/guandan/) · [benchmarks/guandan/](benchmarks/guandan/)
- [G 教授（Prof. G）教学方法论](prof-g/)

---

## 许可说明与引用

> **许可说明**：PlayLemma 的源码、权重、题库与牌谱公开可查看、可下载，采用自定义的 **[PlayLemma Non-Commercial + No-Claude License 1.0](LICENSE)**。本协议为**源码可见（Source-Available）协议，不是 OSI 认可的开源协议**。个人学习、学术研究、非营利教学与非商业评测可免费使用；任何商业用途需事先书面授权，且协议排除 Anthropic 及其关联方。第三方依赖与上游边界见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

如果本项目对你的非商业研究或教学有帮助，可通过 [CITATION.cff](CITATION.cff) 引用：

```bibtex
@software{playlemma2026,
  title  = {PlayLemma: Imperfect-Information Card Game AI, Auditable Benchmarks, and Local Teaching Suite},
  author = {Snseam},
  year   = {2026},
  url    = {https://github.com/Snseam/playlemma}
}
```
