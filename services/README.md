# 三款牌局与教学服务

从仓库根目录双击 [manage.command](../manage.command)，或在终端执行以下命令。默认地址为 [http://127.0.0.1:8765/](http://127.0.0.1:8765/)。

```sh
./playlemma up pp45 guandan doudizhu --mode full
./playlemma smoke
```

- **对弈**　切换游戏会恢复这个浏览器的牌局。点「新对局」选择陪练和座位。点选手牌或用「可选出法」筛选组合，遇到掼蛋配牌要声明用法。斗地主先叫分。点「分析这一手」比较候选动作，选择建议后仍需自己确认出牌。
- **复盘**　点「选择牌局」查找最近 100 局，可继续未结束的牌局。逐手回到自己决策前，当时未公开的信息不会用于解释。掼蛋可以从结算页继续下一副，自动处理升级和进还贡。
- **练习**　写下理由再提交，可按题目目录重练。跑得快的净分、先出完和综合目标分别保存进度。同一目标最近一次答错的题会出现在错题入口。

[跑得快](../projects/pp45/)的报单精确计算以符合公开历史的未见实体牌等权为前提。一般局面用有限采样估计，复盘会把实际选择补入同一批样本。[掼蛋](../projects/guandan/)和[斗地主](../projects/doudizhu/)使用各自的公开信息策略。候选评分的单位和假设见各自的分析说明，不能跨游戏比较或直接当成胜率。

## 管理与存储

- 管理窗口使用独立的随机回环端口和临时访问凭据。关闭终端即可退出管理，停止已部署服务用 `./playlemma down`。管理页操作默认部署，其他实例、离线包、版本校验和备份见[部署说明](../deploy/)。
- `engine` 启用对弈和复盘，`academy` 仅启用练习，`full` 启用全部功能。默认 SQLite 文件为 `~/.local/share/playlemma/profiles/default/data/playlemma.db`。浏览器用 HttpOnly Cookie 对应自己的记录，并用本地存储记住界面位置。请沿用同一浏览器和主机名。清除 Cookie 后无法通过原会话继续访问。
- 本机私用，未提供账号找回、跨设备同步或公网身份验证。不要将端口直接对外开放。数据库及备份含发牌信息和作答理由，应与牌谱一起妥善保管。
- 复盘从种子、规则版本和实际出牌序列还原。若规则变化或动作表不再匹配，服务会拒绝回放。恢复兼容版本后可重试。更新仅改变分析策略时，复盘会提示使用当前版本重新分析。

## HTTP 接口

`GET /healthz` 返回版本、模式和游戏列表。`GET /api/catalog` 另附规则、座位数、策略、可用目标、组件版本和题量。`GET /api/smoke` 按启用的功能调用各档策略、打完一局并复盘首个决策，或判题并读回进度。检查使用独立的内存数据库，不写入用户记录。

其余接口使用 `POST /api/<操作>` 和 `Content-Type: application/json`。每次带上 `game` 和服务签发的 Cookie。座位、选项和动作编号均从 0 起。以下示例使用 Python 标准库，先获取建议再提交，同一次运行复用会话。

```python
from http.cookiejar import CookieJar
import json
from urllib.request import build_opener, HTTPCookieProcessor, Request

client = build_opener(HTTPCookieProcessor(CookieJar()))

def call(route, **fields):
    body = json.dumps(dict(game="doudizhu", **fields)).encode()
    req = Request("http://127.0.0.1:8765/api/" + route, body,
                  {"Content-Type": "application/json"})
    with client.open(req) as response:
        return json.load(response)

match = call("start", seat=0, profile="standard")
if match["actions"]:
    turn = dict(id=match["id"], revision=match["revision"])
    move = call("choose", **turn)["choice"]
    after = call("play", **turn, index=move)
    print(after["view"]["prompt"])
```

| 操作 | 除 game 外的字段 | 返回内容 |
| --- | --- | --- |
| `start` | 可选 `seat`、`profile`。掼蛋续局改传 `previous`，值为上一副的局号 | 牌局快照，含 `id`、`revision`、`view`、`actions`、`decisions` 和 `result` |
| `history`、`state` | 列表不需额外字段，快照需 `id` | 我的牌局列表或单局快照 |
| `choose`、`analyze` | `id`、`revision`。分析可传 `objective` 及希望比较的 `index` | 陪练的选择，或当前局面的分析与依据 |
| `play` | `id`、`revision`、`index` | 裁判执行动作，自动走到下一次需要你行动或终局 |
| `review` | `id`、`step`，可选 `objective` | 取 `decisions` 中的 `step`，还原自己决策前的牌局、选择和分析 |
| `lessons` | 可选 `objective` | 公开题目和该目标下的练习进度 |
| `grade` | `lesson` 为题号，`index` 为选择，可选 `objective`、`reason` | 正误、并列最佳选项和讲解，并记录此次作答 |

重复提交最后一次相同出牌会返回已有结果。不同选择遇到过期版本会收到 HTTP 409，请先重新获取 `state`。牌局接口不会返回未公开的底牌、其他玩家手牌或发牌种子。

## 离线管理包

在打包机上用 `python3.12 -m manager.pack -o /tmp/PlayLemma.zip`，已有锁定的 NumPy wheel 时可再加 `--wheel-dir /path/to/wheels` 完全离线打包。脚本调用部署器生成三款游戏的运行包，只添加管理入口、必要的部署文件和使用说明。不会复制牌局、数据库、日志或系统配置。

核对打印的 ZIP 摘要，macOS 可用 `shasum -a 256 /tmp/PlayLemma.zip`。在与 wheel 匹配的系统和处理器上解压，保留整个目录，双击 `manage.command` 后点击「一键部署」。目标机仍需 CPython 3.12，跑得快对弈还需要 clang++ 和 make。管理入口会强制离线并校验内置运行包。已有其他版本时须显式更新。ZIP 包遵循仓库根目录 [LICENSE](../LICENSE) 许可条款。

## 开发复核

装好根目录依赖后可运行 `make test-services PYTHON=python3.12`。这会在源码目录构建跑得快推理库，若有从源码直接运行的进程，先退出它以免覆盖已加载的库。部署器使用单独的版本目录。通过 `python3 scripts/fetch_assets.py fetch --group guandan-benchmarks --group doudizhu-benchmarks` 恢复冻结牌谱后，可运行 `make check-games PYTHON=python3.12` 只读复核两款新游戏的实验和牌谱。
