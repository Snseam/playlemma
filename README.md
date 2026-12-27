# PlayLemma · 弈算经

<p align="center">
  <strong>Master the game. Understand every move.</strong><br>
  精通博弈，知其所以然。
</p>

<p align="center">
  <a href="README.md"><strong>中文</strong></a> ·
  <a href="README_EN.md">English</a> ·
  <a href="LICENSE">License (NC + No-Claude)</a> ·
  <a href="THIRD_PARTY_NOTICES.md">Third-Party Notices</a> ·
  <a href="CITATION.cff">Cite</a>
</p>

<p align="center">
  <img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white">
  <img alt="License" src="https://img.shields.io/badge/License-PlayLemma--NC--NoClaude--1.0-145951">
  <img alt="ModelScope" src="https://img.shields.io/badge/ModelScope-Models%20%26%20Benchmarks-624AFF">
  <img alt="Hugging Face" src="https://img.shields.io/badge/Hugging%20Face-Models%20%26%20Benchmarks-FFD21E">
</p>

PlayLemma 是一个面向牌类不完全信息博弈的研究与教学工程，当前覆盖 **跑得快（PP45）**、**斗地主（DDZ54）**、**掼蛋（GD108）** 三款游戏：从规则建模与小残局精确求解出发，构建可离线复核的对弈引擎与 132 道教学题库，并提供零重依赖的本机一键部署、对弈、逐手复盘与分层练习服务。

> **使用范围与许可**：本仓库采用自定义源码公开协议 **[PlayLemma Non-Commercial + No-Claude License 1.0](LICENSE)**（仅限个人学习、学术研究与非营利教学，且明确排除 Anthropic/Claude 及相关爬取与训练管线；商业授权请通过 GitHub 联系维护者）。第三方基线模型与上游边界声明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

---

## 界面预览

<table>
  <tr>
    <td width="50%">
      <img src="docs/screenshots/play-pp45.png" alt="跑得快 PP45 对弈与实时策略分析">
      <p align="center"><sub><strong>跑得快 · PP45</strong>：V12 deep 实时对比候选出法、期望净分与先出完率</sub></p>
    </td>
    <td width="50%">
      <img src="docs/screenshots/play-doudizhu.png" alt="斗地主 DDZ54 V4.1 牌桌与候选评估">
      <p align="center"><sub><strong>斗地主 · DDZ54</strong>：V4.1 蒸馏与短残局证明，实时给出牌型结构拆解</sub></p>
    </td>
  </tr>
  <tr>
    <td width="50%">
      <img src="docs/screenshots/play-guandan.png" alt="掼蛋 GD108 四人牌桌与配牌让牌分析">
      <p align="center"><sub><strong>掼蛋 · GD108</strong>：V2 余牌搜索，识别红桃级牌配牌与让对家接风</sub></p>
    </td>
    <td width="50%">
      <img src="docs/screenshots/academy-pp45.png" alt="跑得快第一课报单决策练习与数学讲解">
      <p align="center"><sub><strong>教学题库 · 132 题</strong>：先作答再看严格有理数讲解与目标损失计算</sub></p>
    </td>
  </tr>
</table>

---

## 三款游戏核心实力与复核规模

以下均为仓库内可独立复核的冻结对照结果（详见对应目录的协议与牌谱）：

| 游戏与规则 | 线上默认引擎 | 线上模型体积 / 单步耗时 | 代表性冻结对照与研究验证 | 教学题库 |
| --- | --- | --- | --- | --- |
| **[跑得快 · PP45](projects/pp45/)**<br>`qsai2_pp45_v1` | [V12 deep / V11 / 三目标引擎](engines/pp45/) | 0.71 MiB（7 文件）<br>C++17 原生推理 | `V12 deep` 对完整 K48 胜率 **52.14%**、场均净分 **+0.204**（12,288 局换座）；`V13 Specialist` 对 `deep` **50.05% / +0.013**（8,192 局）；**28 份**精确均衡证书、**15,360 局**起手对照、**2,628 文件** SHA-256 归档 | [101 题](academy/pp45/)<br>净分/胜率/综合三目标 |
| **[斗地主 · DDZ54](projects/doudizhu/)**<br>`DDZ54-call-v1` | [V4.1 蒸馏与残局 / V1 快速](engines/doudizhu/) | **41.5 KiB**（纯 Python 标准库）<br>~0.92 ms/步 | `V4.1` 整队换边对 `V2` **73.18% / +2.740**、对 RLCard V1 **75.00% / +1.536**；离线研究 `V6` 对 DouZero ADP **57.23% / +0.277**、对 WP **52.47% / +0.344**；`V8.1`（16,384 局）对 ResNet / PerfectDou / FPDou(Score/WP) 分别 **51.84% / 56.88% / 53.66% / 52.32%** | [18 题](academy/doudizhu/)<br>叫分、拆牌与残局 |
| **[掼蛋 · GD108](projects/guandan/)**<br>`GD108-v1` | [V2 余牌搜索 / V1 快速配合](engines/guandan/) | 0 B（纯规则 + 搜索）<br>~75 µs/步 | `V2` 独立 520 局同牌换队对 `V1` 头游率 **63.65%** / 净级分 **+0.777**、对独立基线 `reserve` **76.73% / +1.431**；离线自研 `V3` 对 `V2` 净级分 **+0.135**（~100 µs/步）；另含 V4–V9 与 317 个共同残局离线研究 | [13 题](academy/guandan/)<br>级牌、红桃配牌与进还贡 |

> **说明**：表中的第三方强基线研究（如斗地主 V6/V7/V8.1、掼蛋 DanLM/DanZero 对照）均仅作离线实验脚本保留，**第三方权重不随 PlayLemma 任何仓库分发**。

---

## 一键启动（本机私用）

**系统要求**：macOS 或 Linux（Windows 请使用 WSL2），Python 3.12（或 `uv`）；启用跑得快对弈另需 `clang++` 和 `make`。主仓库已内置三款游戏运行所需的全部 **0.75 MiB** 核心权重（8 个文件）与 132 道题库，克隆后即可直接启动，无需额外下载模型。

- **macOS 图形化入口**：双击 [manage.command](manage.command)，勾选游戏，点击「一键部署」。
- **命令行入口**：

```sh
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

详细接口与运维说明见 [services/README.md](services/README.md) 和 [deploy/README.md](deploy/README.md)。

---

## 仓库分层与模型 / 实验数据拉取

为保持 GitHub 主仓轻量（约 19 MB，含源码、界面预览与核心运行权重），PlayLemma 将资产按用途拆分为三部分：

| 仓库 | 内容 | 推荐访问渠道 |
| --- | --- | --- |
| **GitHub 主仓**（本仓库） | 全部源码、三款游戏线上运行核心权重（0.75 MiB，8 文件）、132 道题库、部署器、文档与测试 | [GitHub (`Snseam/playlemma`)](https://github.com/Snseam/playlemma) |
| **PlayLemma-Models** | 134 个自研研究与历史检查点（34.62 MiB，含 PP45 V8–V14 / League13 / 地区规则快适 / 掼蛋 V3–V9 模型）及 8 个线上权重镜像 | 魔搭 `snseam/PlayLemma-Models` · Hugging Face `snseam/PlayLemma-Models` |
| **PlayLemma-Benchmarks** | 5 个确定性 `.tar.gz` 实验归档包（122.09 MiB 压缩 / 392.23 MiB 解压，共 8,192 文件）+ 可在线预览的标准化 `samples/*.jsonl` | 魔搭 `snseam/PlayLemma-Benchmarks` · Hugging Face `snseam/PlayLemma-Benchmarks` |

如需复现完整离线评测或加载研究检查点，可使用内置纯标准库脚本按需拉取（支持魔搭与 Hugging Face 双镜像，自动适配分支并逐项校验 SHA-256）：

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

> 第三方外部对比权重（DouZero / ResNet / PerfectDou / FPDou / HyperDou / DanZero / DanLM / Kuapao 等）不随 PlayLemma 任何仓库分发，均由对应实验脚本按上游地址与 SHA-256 下载至被 Git 忽略的 `cache/` 目录。

---

## 本地开发与复核

若已安装 `uv`，可用 `PY="$(uv python find 3.12)"` 获取 Python 3.12 解释器；若本机已有 Python 3.12 虚拟环境，直接用 `python3` 即可：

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
- [Prof. G 教学方法论](prof-g/)

---

## 引用（Citation）

如果本项目对你的非商业研究或教学有帮助，可通过仓库内置的 [CITATION.cff](CITATION.cff) 引用：

```bibtex
@software{playlemma2026,
  title  = {PlayLemma: Imperfect-Information Card Game AI, Auditable Benchmarks, and Local Teaching Suite},
  author = {Snseam},
  year   = {2026},
  url    = {https://github.com/Snseam/playlemma}
}
```
