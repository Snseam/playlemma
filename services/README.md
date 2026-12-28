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
- 默认供本机私用，未提供账号找回、跨设备同步或实名验证。不要将端口直接对外开放。数据库及备份含发牌信息和作答理由，应与牌谱一起妥善保管。
- 复盘从种子、规则版本和实际出牌序列还原。若规则变化或动作表不再匹配，服务会拒绝回放。恢复兼容版本后可重试。更新仅改变分析策略时，复盘会提示使用当前版本重新分析。

## 掼蛋标准陪练自动更新（可选）

在包含 `evolution.gd_policy` 的服务端，把 `PLAYLEMMA_GD_CHAMPION` 设为 GD108-v1 策略快照的绝对路径。服务只需读取权限，发布端应在同一目录原子替换 JSON 文件。独立离线包默认不含该模块，保持环境变量未设置即可使用原版 V2。

- `GET /api/catalog` 中掼蛋的 `policy_status` 表示新开标准桌的策略。有效快照为 `champion`，`policy_version` 是模型的完整 SHA-256。文件缺失时为 `baseline`，使用 V2。文件损坏、规则或摘要不符、模型无法校验时为 `unavailable`，新开标准桌返回 HTTP 503。后两种状态的版本均为 `null`。未配置且没有已固定策略的牌局时，保留原接口字段。
- 以 `start` 返回的 `policy_version` 为本桌实际版本。`state`、`play`、`choose`、`history` 的相应记录以及分析和复盘的 `position` 均沿用它。未使用快照的桌不带该字段。`component` 和 `analyzed_by` 仍标识发布组件。分析和复盘建议来自 V2，练习按原题库判分。
- 模型与版本随牌局保存在同一 SQLite 数据库的 `gd_policies` 表中。继续下一副继承本桌策略。晋级、回滚或停用此配置只影响新桌，旧桌和快速陪练保持原策略。备份时保留完整数据库。要继续使用已固定模型的牌桌，运行环境仍需包含兼容的策略模块。

## 同机 HTTPS 反向代理

在已备好三款游戏资源的运行目录中启动。将示例 IPv4 替换为实际地址，数据目录须由服务用户独占并持久保存。

```sh
python3.12 -B -m services.server --host 127.0.0.1 --port 8765 \
  --origin https://192.0.2.10:8443 --data-dir /var/lib/playlemma/play
```

- 代理负责 TLS、限流和日志脱敏。将 `/play` 重定向到 `/play/` 并保留查询串。转发时剥离 `/play/` 前缀，保留含端口的原始 Host 和原始 Origin。所有请求都校验 Host，POST 必须带精确匹配的 HTTPS Origin，GET 可省略 Origin。回环健康检查也须向 `/healthz` 发送相同 Host。
- `/play/?game=pp45`、`/play/?game=guandan`、`/play/?game=doudizhu` 直达相应牌桌。「返回擂台」指向同源根目录。代理模式下 `/api/catalog` 增加 `proxy: true`，隐藏本机自检，`/api/smoke` 返回 404。服务最多并行处理 16 个请求，POST 请求体上限 16 KiB。
- 匿名 Cookie `__Secure-playlemma-play` 限定 `Path=/play/`，启用 Secure、HttpOnly、SameSite=Strict。签名绑定外部源，密钥为数据目录下的 `.play-session.key`（0600）。备份或迁移须同时保留数据库与密钥。丢失密钥或更改外部源后，旧会话无法续用。同源其他页面也须可信，Cookie 路径无法隔离同源脚本。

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

核对打印的 ZIP 摘要，macOS 可用 `shasum -a 256 /tmp/PlayLemma.zip`。在与 wheel 匹配的系统和处理器上解压，保留整个目录，双击 `manage.command` 后点击「一键部署」。目标机仍需 CPython 3.12，跑得快对弈还需要 clang++ 和 make。管理入口会强制离线并校验内置运行包。已有其他版本时须显式更新。ZIP 包仅供内部使用。

## 开发复核

已有推理库时可用 `python3.12 -B -m unittest services.test_service services.test_gd_champion` 与 `node --test services/test_client.js` 分别复核服务和前端导航。装好根目录依赖后可运行 `make test-services PYTHON=python3.12`。这会在源码目录构建跑得快推理库，若有从源码直接运行的进程，先退出它以免覆盖已加载的库。部署器使用单独的版本目录。`make check-games PYTHON=python3.12` 只读复核两款新游戏的实验和牌谱。
