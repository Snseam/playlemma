# PlayLemma · 弈算经

**Master the game. Understand every move.** · 精通博弈，知其所以然。

[English](README_EN.md) · [ModelScope](https://www.modelscope.cn/models/snseam/PlayLemma-Models) · [Hugging Face](https://huggingface.co/snseam/PlayLemma-Models) · [Release v1.0.0](https://github.com/Snseam/playlemma/releases/tag/v1.0.0) · [Benchmarks](benchmarks/)

PlayLemma 研究棋类与牌类游戏中的决策。我们从规则推导数学问题，训练和检验对弈引擎，再由 **Prof. G（Professor Gambit，G 教授）** 把关键决策讲成玩家可以复算、练习和迁移的课程。

![PlayLemma 本地对弈、逐手分析与教学练习演示](docs/screenshots/demo.gif)

## 模型表现

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/benchmarks-zh-dark.png">
  <img alt="PlayLemma 三款棋牌模型表现与单步耗时对照" src="docs/assets/benchmarks-zh-light.png" width="100%">
</picture>

[三项同牌换座对照与适用范围](benchmarks/paired-release.md)涵盖跑得快 P3、掼蛋 V12 Omni，以及斗地主 V9、V8.1 和 D4。

| 游戏 | 引擎 | 对照 | 局数 | 胜率 / 头游率 | 净分 / 级分 | 耗时 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| PP45 | **V12 deep** *(线上)* | K48 基线 | 12,288 | **52.14%** | **+0.204** | 15.5 ms |
| DDZ54 | **[V9](benchmarks/doudizhu/v9_acceptance.json)** | V4.1 | 1,020 | **75.10%** | **+4.288** | 3.52 ms |
| DDZ54 | **V4.1** *(历史)* | V2 / RLCard V1 | 384 | **73.2% / 75.0%** | **+2.74 / +1.54** | 0.92 ms |
| DDZ54 | **V8.1** *(离线)* | PerfectDou / FPDou / ResNet | 16,384 | **51.8%–56.9%** | **+0.17–+0.44** | 5.1 ms |
| GD108 | **V2** *(标准档)* | V1 / reserve | 520 | **63.7% / 76.7%** | **+0.78 / +1.43** | 75 µs |
| GD108 | **V5** *(离线)* | 317 共同残局 | 317 | **100.0%** *(0 失误)* | — | 168 µs |

全部评测采用同牌换座或整队换边并附 SHA-256 校验，完整协议与更多版本（V11、V13、V5/V6、V3 等）见 [benchmarks/](benchmarks/)。

## 一键启动

macOS 双击 [manage.command](manage.command)，勾选游戏，点击「一键部署」。自检通过后点击「打开服务」。默认在本机 [127.0.0.1:8765](http://127.0.0.1:8765/) 同时开放对弈、复盘和练习，退出管理窗口后牌桌继续运行。

也可以从仓库根目录通过命令行启动。需 Python 3.12 或 `uv`；跑得快对弈另需 C++17 编译器，部署器会在独立环境自动准备 NumPy 和推理库。仅练习可用 `--mode academy`，仅对弈和复盘可用 `--mode engine`。

```sh
./playlemma up pp45 guandan doudizhu --mode full
./playlemma status
./playlemma smoke
```

只传一个游戏名即可单独启用，已有缓存或离线包时可加 `--offline`。用 `./playlemma update` 更新，`./playlemma rollback` 回退，`./playlemma down` 停止服务并保留学习记录。

| 游戏与规则 | 陪练 | 在牌桌上试一试 |
| --- | --- | --- |
| [跑得快 · PP45](projects/pp45/) | [V12 deep、P3、V11 和三种目标](engines/pp45/) | 比较先出完和多得分，练习 [101 道报单决策](academy/) |
| [掼蛋 · GD108](projects/guandan/) | [V12 Omni、V2 余牌搜索、V1 快速配合](engines/guandan/) | 识别配牌、给对家让牌、升级续局，做 [13 道练习](academy/guandan/) |
| [斗地主 · DDZ54](projects/doudizhu/) | [V9 信念搜索与快棋](engines/doudizhu/) | 从叫分到结算，复盘农民配合，做 [18 道练习](academy/doudizhu/) |

[玩法、数据与 HTTP 接口](services/) · [部署、离线包和回滚](deploy/) · [评测与可复算牌谱](benchmarks/)

## 001　[跑得快 · PP45](projects/pp45/)

两人、45 张牌，每人 15 张，另有 15 张局外牌。手里有 `3457777`，对手只剩一张，你可以四带三直接走完，也可以先打炸弹。**如果目标是多得分，你选哪一种？**

[先做第一课](academy/pp45-01.md) · [试玩同牌换座](arena/) · [小牌堆均衡](research/pp45/) · [完整规则实测](research/pp45_full/) · [三目标引擎](engines/pp45/) · [100 道报单题](academy/pp45/) · [规则](projects/pp45/reports/rules.txt)

```sh
make lesson
make goals
make practice ARGS="--count 5 --objective net"
```

`win` 追求先出完，`net` 追求新增净分，`balanced` 同时奖励先出完与净分。以上命令仅需 Python 3.12 标准库；完整复核与阶段重算见 [第一阶段成果](benchmarks/stage1/) 与 [开局预实验](benchmarks/v14/)。

## 002　[掼蛋 · GD108](projects/guandan/)

四人两副牌，对家为队友。级牌从 2 打到 A，红桃级牌可配牌。上一副的名次决定下一副的进贡、还贡和先手。**为什么有时要拆炸弹拼顺子，有时要把出牌权留给对家？**

[练习与讲解](academy/guandan/) · [残局推导](research/guandan/) · [换队评测与 V3 改选实验](benchmarks/guandan/)

## 003　[斗地主 · DDZ54](projects/doudizhu/)

三人一副牌，无癞子，每人一轮递增叫分，全不叫则流局。农民同胜负。**叫地主后的胜率能否直接决定要不要加叫？** 训练一版叫分模型，再用独立发牌检验。

[练习与讲解](academy/doudizhu/) · [叫分与残局推导](research/doudizhu/) · [轮座评测与 V3 叫分实验](benchmarks/doudizhu/) · [V4.1 换边评测](benchmarks/doudizhu/followup.json)

## 从问题到实战

- [地区规则适配设计与离线验证](docs/rule-variants.md) — 同一玩法只改一条规则，哪些计算能复用，模型如何补训，又怎样证明新打法更强？
- [跑得快参数生成实验](benchmarks/pp45_transfer/) — 炸弹奖励从 1 分改成 2 分，同一手牌会怎么出？
- [生成参数后再自对弈](benchmarks/pp45_adapt/) — 补训 128、512、1,024 副能否超过刚生成的策略？
- [带原策略约束的强化学习](benchmarks/pp45_kl/) — 限制出牌概率的变化能否减少退化？
- [按局面调节约束强度](benchmarks/pp45_dynamic/) — 新规则改变出牌倾向时，该多试还是少改？
- [持续进化与门控验证](evolution/) — 对局采样、门控淘汰与版本回滚的自动化闭环。

| 入口 | 跑得快里的例子 |
| --- | --- |
| [Prof. G · G 教授](prof-g/) | 如何在解释一步牌时区分规则、计算结果和假设？ |
| [Research · 数学研究](research/) | 先手值多少，起手牌和对手过牌如何改变价值？ |
| [Engines · 对弈引擎](engines/) | 用 V11 做低延迟决策，用 V12 deep 做通用对照，向 V13 和 League13 发起挑战。 |
| [Academy · 课程](academy/) | 读两节讲义，用 100 道报单题练习比较不同打法。 |
| [Arena · 对弈](arena/) | 同一副牌互换座位，观察第十手的 Q 和 K。 |
| [Benchmarks · 评测](benchmarks/) | 检查冻结协议、换座结果、计算预算和结论边界。 |

## 模型权重与完整牌谱

本仓直接内置三款游戏线上运行所需的 `0.75 MiB` 核心权重与 132 道教学题，克隆即可开跑。历史检查点、规则适配权重与完整牌谱归档托管在魔搭与 Hugging Face（双端完全镜像）：

| 资产 | 镜像入口 | 内容与体积 |
| --- | --- | --- |
| **PlayLemma-Models** | [ModelScope](https://www.modelscope.cn/models/snseam/PlayLemma-Models) · [Hugging Face](https://huggingface.co/snseam/PlayLemma-Models) | 142 文件 · `34.6 MiB`（V8–V14、规则适配、斗地主/掼蛋权重） |
| **PlayLemma-Benchmarks** | [ModelScope](https://www.modelscope.cn/datasets/snseam/PlayLemma-Benchmarks) · [Hugging Face](https://huggingface.co/datasets/snseam/PlayLemma-Benchmarks) | 132 题在线预览 + 8,192 文件完整归档（`122 MiB`） |

```sh
# 按需拉取并校验 SHA-256（中国大陆推荐 --mirror modelscope，海外可用 --mirror hf）
python3 scripts/fetch_assets.py list
python3 scripts/fetch_assets.py fetch --mirror modelscope --group pp45-models --group pp45-archive
python3 -B benchmarks/check_archive.py --full
```

## 许可与引用

PlayLemma 采用自定义的 **[PlayLemma Non-Commercial + No-Claude License 1.0](LICENSE)**（源码可见、仅限非商业用途，非 OSI 认可的开源协议）。个人学习、学术研究、非营利教学与非商业评测可免费使用；任何商业用途须事先书面授权，且协议排除 Anthropic 及其关联方。第三方归属说明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

<details>
<summary>BibTeX 引用</summary>

```bibtex
@software{playlemma2026,
  title   = {PlayLemma: Research, Engines, Benchmarks, and Pedagogy for Imperfect-Information Card Games},
  author  = {Snseam},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/Snseam/playlemma}
}
```

</details>
