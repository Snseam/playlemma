# PlayLemma · 弈算经

**Master the game. Understand every move.**<br>
精通博弈，知其所以然。

PlayLemma 是一个面向牌类不完全信息博弈的研究与教学工程，当前覆盖 **跑得快（PP45）**、**斗地主（DDZ54）**、**掼蛋（GD108）** 三款游戏：从规则与数学分析出发，构建可复核的对弈引擎与教学题库，并提供本机一键部署、对弈、复盘与练习服务。

> **使用范围与许可**：本仓库采用自定义源码公开协议 **[PlayLemma Non-Commercial + No-Claude License 1.0](LICENSE)**（仅限非商业用途，且明确排除 Anthropic/Claude 及相关爬取与训练管线）。第三方基线模型与上游归属见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

---

## 一键启动（本机私用）

**系统要求**：macOS 或 Linux（Windows 请使用 WSL2），Python 3.12（或 `uv`）；启用跑得快对弈另需 `clang++` 和 `make`。主仓库已内置三款游戏运行所需的全部核心权重（约 2.8 MB），克隆后即可直接启动，无需额外下载大模型。

- **macOS 图形化入口**：双击 [manage.command](manage.command)，勾选游戏，点击「一键部署」。
- **命令行入口**：

```sh
./playlemma doctor pp45 guandan doudizhu --mode full
./playlemma up pp45 guandan doudizhu --mode full
./playlemma status
./playlemma smoke
```

启动后访问 `http://127.0.0.1:8765/` 即可同时体验三款游戏的对弈、逐手复盘与分层练习。

- 仅启用某一款：`./playlemma up pp45 --mode full`
- 仅教学（纯标准库，无需编译）：`./playlemma up pp45 guandan doudizhu --mode academy`
- 升级、回滚与停服保数据：`./playlemma update` / `./playlemma rollback` / `./playlemma down`
- **安全边界**：服务默认仅监听 `127.0.0.1` 回环地址、按浏览器 Cookie 隔离本地记录，未包含账号鉴权，请勿直接暴露至公网。

| 游戏与规则 | 线上默认陪练 | 在牌桌上试一试 |
| --- | --- | --- |
| [跑得快 · PP45](projects/pp45/) | [V12 deep、V11 及三目标引擎](engines/pp45/) | 比较先出完与多得分，练习 [101 道报单决策](academy/pp45/) |
| [斗地主 · DDZ54](projects/doudizhu/) | [V4.1 蒸馏与残局、V1 快速](engines/doudizhu/) | 从叫分到结算，复盘农民配合，练习 [18 道决策题](academy/doudizhu/) |
| [掼蛋 · GD108](projects/guandan/) | [V2 余牌搜索、V1 快速配合](engines/guandan/) | 识别红桃配牌、让牌与进还贡，练习 [13 道决策题](academy/guandan/) |

详细接口与运维说明见 [services/README.md](services/README.md) 和 [deploy/README.md](deploy/README.md)。

---

## 仓库分层与模型 / 实验数据拉取

为保持 GitHub 主仓轻量（约 17 MB），PlayLemma 将资产按用途拆分为三部分：

| 仓库 | 内容 | 推荐访问渠道 |
| --- | --- | --- |
| **GitHub 主仓**（本仓库） | 全部源码、三款游戏线上最小运行权重（~2.8 MB）、教学题库、部署器、文档与测试 | GitHub |
| **PlayLemma-Models** | 自研研究与历史检查点（PP45 V8–V14 / League13 / 地区规则快适权重、掼蛋研究模型等） | 魔搭 ModelScope / Hugging Face |
| **PlayLemma-Benchmarks** | 按实验分组打包的复现牌谱、训练样本与完整冻结归档（`.tar.gz`） | 魔搭 ModelScope / Hugging Face |

如需复现完整离线评测或加载研究检查点，可使用内置标准库脚本按需拉取（支持魔搭与 Hugging Face 双镜像，并逐项校验 SHA-256）：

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
