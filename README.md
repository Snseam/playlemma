# PlayLemma · 弈算经

**Master the game. Understand every move.**<br>
精通博弈，知其所以然。

PlayLemma 研究棋类与牌类游戏中的决策。我们从规则推导数学问题，训练和检验对弈引擎，再由 **Prof. G（Professor Gambit，G 教授）** 把关键决策讲成玩家可以复算、练习和迁移的课程。

## 001　[跑得快 · PP45](projects/pp45/)

两人、45 张牌，每人 15 张，另有 15 张局外牌。手里有 `3457777`，对手只剩一张，你可以四带三直接走完，也可以先打炸弹。**如果目标是多得分，你选哪一种？**

[先做第一课](academy/pp45-01.md)　·　[试玩同牌换座](arena/)　·　[查阅实验结果](benchmarks/)　·　[查看规则](projects/pp45/reports/rules.txt)

### 第一阶段成果

[阶段报告与复核记录](benchmarks/stage1/)　·　[小牌堆均衡](research/pp45/)　·　[完整规则实测](research/pp45_full/)　·　[三目标引擎](engines/pp45/)　·　[开局预实验](benchmarks/v14/)　·　[100 道报单题](academy/pp45/)

```sh
make goals
make practice ARGS="--count 5 --objective net"
```

`win` 追求先出完，`net` 追求新增净分，`balanced` 同时奖励先出完与净分。练习先选动作和理由，再看各条路线及损失。上面两条命令只需 Python 3.12 标准库。

### 本地开始

在仓库根目录执行。第一课只用 Python 标准库。模型演示在 Apple Silicon、Python 3.12、NumPy 2.3.5 和支持 C++17 的 clang++ 上验证。

```sh
make lesson
```

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
make verify
make test
make demo ARGS="--moves"
```

装好依赖后，以上演示和复核均在本地运行。首次演示会编译推理库，无需模型服务、GPU 或外部对手权重。`make stage1` 检查本阶段的证书、测试、牌谱和答案。`make reproduce-stage1` 从头重算本阶段实验。历史比赛另用 `make audit` 复核。

## 从问题到实战

| 入口 | 跑得快里的例子 |
| --- | --- |
| [Prof. G · G 教授](prof-g/) | 如何在解释一步牌时区分规则、计算结果和假设？ |
| [Research · 数学研究](research/) | 先手值多少，起手牌和对手过牌如何改变价值？ |
| [Engines · 对弈引擎](engines/) | 用 V11 做低延迟决策，用 V12 deep 做通用对照，向 V13 和 League13 发起挑战。 |
| [Academy · 课程](academy/) | 读两节讲义，用 100 道报单题练习比较不同打法。 |
| [Arena · 对弈](arena/) | 同一副牌互换座位，观察第十手的 Q 和 K。 |
| [Benchmarks · 评测](benchmarks/) | 检查冻结协议、换座结果、计算预算和结论边界。 |

**私有研究仓库** · 保留所有权利。源码、模型、数据与教程未经授权不得对外发布。第三方材料适用各自的权利声明。
