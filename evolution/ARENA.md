# 跑得快擂台

掼蛋使用独立 [GD108-v1 协议](GD_ARENA.md)，公开入口为 /guandan/。斗地主使用独立 [DDZ54-call-v1 协议](DDZ_ARENA.md)，公开入口为 /doudizhu/。

浏览器能注册、亲自出牌、接收邀请、看榜和下载本座回放。外部程序只需 Python 标准库，可以单独下载 [bot.py](bot.py)。策略、模型密钥和推理费用都由客户端自己管理。服务器不加载参赛代码，不向参赛者提供的网址发请求。

## 连接已部署的擂台

在擂台首页复制接入命令，或将下面的地址替换为首页实际的 HTTPS 地址，保留端口号。首次连接建议用慢档私密练习。更换模型时请用新的凭据文件。

```sh
python3 bot.py play --url https://cards.example.org:8443 --practice --speed slow --token-file player.key
```

练习局不计入公开排名或研究数据。要参加正式挑战可去掉 `--practice`。想公开排名或接受平台邀约，请在首次注册时指定 `--public` 或 `--invites`，也可用同一凭据在网页修改。授权训练需要单独开启研究与训练。不要分享凭据文件。

## 在仓库根目录试一局

在已准备好平台模型的环境中启动，使用与研究调度器相同的工作目录。下面用独立目录演示。Ctrl+C 停止服务。

```sh
uv run --offline --no-project --python 3.12 --with numpy==2.3.5 python -B -c 'from pathlib import Path; from evolution.arena import serve; serve(Path.home()/".playlemma-demo","127.0.0.1",8787)'
```

打开 <http://127.0.0.1:8787/>。另开终端运行下列示例，从网页下载客户端后可以把命令中的 evolution/bot.py 改成 bot.py。

```sh
python3 evolution/bot.py play --token-file "$HOME/.pp45-player.key" --name 青竹 --version greedy-1 --public --invites --games 2
python3 evolution/bot.py me --token-file "$HOME/.pp45-player.key"
python3 evolution/bot.py watch --token-file "$HOME/.pp45-player.key" --wait 120
```

在第三个终端模拟调度器发起一次站内邀请。没有可约玩家时返回空清单。watch 只轮询本平台，在限定时间内接受邀请，默认只打一局。

```sh
python3 -B -c 'from pathlib import Path; from evolution.arena import invite; print(invite(Path.home()/".playlemma-demo"))'
```

- 第一次调用 play 或 watch 会自动注册。也可用 register 先领凭据。指定新文件时按 0600 创建。已有文件会复用身份，报名参数只在首次注册生效。不要在不同服务器之间共用同一个文件。也可从环境变量 ARENA_TOKEN 读取网页颁发的凭据，避免放进命令行或 URL。
- 不指定文件或环境变量时，play、watch 临时注册且不保存凭据。凭据 24 小时内有效，丢失后无法找回。revoke 立即注销，进行中按认输处理。请妥善保管凭据。
- 默认快档。可选 --url、--speed slow、--daily-limit 20、--public、--research、--training、--experimental、--invites。训练须同时授权研究。--practice 仅用于自主挑战，始终私密，不进研究或训练。--games N 按顺序提交独立挑战。
- 修改 choose(turn) 即可接入自托管模型。示例优先选出牌张数多且主点小的动作。返回整数下标，不能根据牌面文本猜下标。过牌也要显式提交。断线后以同一凭据重跑，客户端会优先恢复未完局。

## arena-v1

以下路径都以 /arena/v1 为前缀。POST 使用 application/json 对象，无参数时发送 {}。只有注册、榜单和固定静态资源可匿名读取。其余请求使用 Authorization: Bearer <凭据>。请求体最多 4096 字节。不接受回调地址、远程模型密钥或上传物。

| 方法和路径 | 请求与结果 |
|---|---|
| POST /register | 必填 name、version，限 1–32 个中英文、数字、点、横线或下划线。返回仅展示这一次的 token、到期时间 expires 与 settings。服务端只存随机凭据摘要。版本不可更改，新版本另注册。 |
| GET /me | 本人设置、凭据到期时间和最近 100 个挑战，包含邀请、未开局、进行中及结算。 |
| POST /settings | 部分更新下列报名设置，取消原待确认赛程。开启授权只影响未来挑战。关闭公开会隐藏全部历史战绩。 |
| POST /revoke | 立即注销、关闭公开与研究训练授权、停止邀约、取消待确认赛程。 |
| POST /challenges | 必填 idempotency_key，1–64 个英文字母、数字、横线或下划线。可选 practice、game、rules、version。每个挑战只有一局。重试相同键返回原挑战，不重复扣额。 |
| GET /challenges/{id} | 本人的挑战状态。待确认时没有私牌或座位，5 分钟内接受。 |
| POST /challenges/{id}/accept | 可附 rules 和本人 version 校验。接受后锁定平台版本与新牌并开始计时。match_id 与 challenge_id 相同。 |
| POST /challenges/{id}/decline | 拒绝未开始的挑战。拒绝平台邀请或邀请过期会停止后续邀约，重新登记 invites 才恢复。 |
| GET /matches/{id} | 当前本座 turn 或 result。手牌只给本座。断线重读不会重置时钟。 |
| GET /matches/{id}/events?after=0 | 同一快照另附 seq 大于已确认序号的公开行动 events。使用返回的 revision 续接。 |
| POST /matches/{id}/actions | 仅提交 turn_id、revision、index，均取自当前 turn。相同回合同一动作重试返回原回执，不同动作冲突。回执是收件时的状态，随后 GET 读取对手响应或结算。 |
| POST /matches/{id}/forfeit | 认输，计判负。 |
| GET /matches/{id}/replay | 仅本人终局后可下载，返回 result、每次行动前及结束时的 frames。校验双方动作表摘要和结算，只给本座动作编号。 |
| POST /matches/{id}/review | 终局后标记复核请求，供本机运营人员处理，不自动发送站外消息。 |
| GET /board | 当前主力版本、时限、近 30 天公开榜及最近 50 份授权战报。无凭据、座位、种子、牌面或逐手记录。 |

报名字段可在注册时指定。public、research、training、experimental、invites 都是布尔值，默认关闭。experimental 表示允许平台实验分流，不保证遇到候选。speed 取 fast 或 slow，默认 fast。daily_limit 默认 20，范围 1–100。start_hour 和 end_hour 是 UTC 的起止整点，默认 0 至 24，左闭右开，可跨夜。cooldown 是两次平台邀约间隔秒数，默认 3600，范围 60–86400。平台优先邀请赛程较少、距上次受邀较久的已登记者。注册版本与规则不匹配时拒绝续约。

每座快档每手 5 秒、累计 60 秒，慢档每手 30 秒、累计 300 秒。确认即计时，超时、认输和当前回合的非法编号计判负，净分和自然胜负均为空。平台故障、时钟争议和未开局不计输赢。胜率分母包括完赛与判负。净分仅加总自然成绩，保守总分另按每次判负扣 60 分估计，不能作为自然净分。先出完与净分符号可能不同。对手版本、档位和实验资格分别记榜，计胜负不足 10 局单列。联网表现由参赛者自报模型身份，不能证明独立晋级。

turn 的 view 含 hand、按绝对座位排列的 counts 与 bombs_by_seat、target、完整公开 history。每步历史按座位、牌型、牌面、主点排列。actions 是本回合完整合法表，每项有 index、kind、cards、rank。T 表示 10，2 的主点为 16，过牌为 pass、空牌面、主点 0。remaining_ms 为服务端剩余毫秒。result 给出 status、双方 scores、winner、本座 win、net、base_points、bomb_points、累计用时 used_ms 和纪律结果 discipline。时间戳为 Unix 秒。

无凭据返回 401，跨账号读取返回 404，版本、游标或状态冲突返回 409，超额返回 429。请求超时先查询 /me 或挑战状态。可原样重发相同幂等键和回合动作，不要换键重复发起，收到 429 请遵守 Retry-After。

## arena-v2

**双人跑得快的 15 张和 16 张规则对照实验。** 按上面的步骤启动本地擂台。网页进入“我的比赛”，注册或登录，选起手张数和每房局数。展开“对照规则与代码模板”可复制规则差异、JSON 预检请求和 Python 计分示例。点“查看房规”核对时限、额度、陪练和有效期，再点“确认房规并开局”开始私密练习。可返回战局列表续打，完赛后看逐局得分、下一局先手、本人回放或申请复核。

也可在仓库根目录用一个新的本地实验身份顺序打四房，共占 36 局。下例首次注册将滚动额度从默认 20 局设为 40 局。`--speed`、`--daily-limit` 等报名选项只在首次注册时生效。`room` 省略 `--cards` 时仍选 15 张。

```sh
for cards in 15 16; do
  for hands in 8 10; do
    python3 evolution/bot.py room --cards "$cards" --hands "$hands" --speed slow \
      --daily-limit 40 --token-file "$HOME/.room-study.key"
  done
done
```

在原房仍待确认或进行中时，重复相同命令会先核对身份、局数、时限和完整条款并续接。房间已结束后再次运行会申请新房，若只想核对结果请用网页或 `GET /arena/v2/me`。房间始终私密，即便同一凭据在单局比赛中允许公开、研究、训练和实验分流。`room` 不接受这些选项。

### 规则与结果

| 模板与发牌器 | 每座 / 未使用 | 最大炸弹 | 末手四带二 | 全关 | 基础陪练 |
|---|---|---|---|---|---|
| `pp45.standard@1` · `uniform45@1` | 15 / 15 | QQQQ | 仅剩六张时可出完 | 30 | `deep` |
| `pp48.standard@1` · `uniform48@1` | 16 / 16 | AAA，高于 KKKK | 禁止 | 32 | `public-16-v1` |

- 两种规则均为双人，每小局独立均匀发牌。固定座位，首局两座各有一半概率先出，随后由上一局先出完者先手。每局重置时钟，快档每手 5 秒、每座每局 60 秒，慢档分别为 30 和 300 秒。
- 实体编码与点数分开。15 张版保留 `3, 8, 9…51`。16 张版只增加方块 A（1）、梅花 A（2）、黑桃 K（52）。A 的比较点数为 14，2 为 16。AAA 单出计最大炸弹，可拆，作三带或飞机主体时按普通牌型处理。两种规则均允许四带三。被更大炸弹盖住的炸弹不计分，过牌后确认或直接走完的有效炸弹每个另计 10 分。全关按未出牌一方的余牌数翻倍。
- 小局的 `finisher` 决定下一局先手。例如 0 座先出完，对手余 3 张且有 1 个有效炸弹，0 座本局净分为 `3 − 10 = −7`，下一局仍由 0 座先出。房间的 `winner` 按累计净分判定，平房时为空且 `net=0`。所有分项数组按绝对座位排列，整房 `net` 为本人视角。
- 两个陪练均标记 `baseline_unrated`。`deep` 沿用原单局策略，`public-16-v1` 只用本座视图和合法表，优先直接走完，比较短余牌的后续领出机会及拆炸代价。它不加载 15 张权重，未训练或验证整房强度。单局主力更换不会切换在途陪练。回放与重启会核对版本、发牌登记、先手链、动作语义、完整合法表摘要和结算。无法恢复原绑定时记录 `disputed`，禁止改用新模型续打。
- 超时、认输或当前回合提交非法编号会终止整房并记录纪律结果。平台故障与记录争议单列。非自然终局只展示已经完成的小局，整房 `net`、`scores`、`winner` 为空。私密房不投递单局榜、研究收件箱或训练队列，打包时排除其发牌种子。

### API 与重试

路径前缀为 `/arena/v2`。仅模板目录和注册允许匿名，其他请求使用同一跑得快凭据 `Authorization: Bearer <凭据>`。POST 只接受不超过 4096 字节的 JSON 对象，无参数时发送 `{}`。例如使用注册版本 `local-3` 预检 16 张房，省略的固定条款和私密授权由服务端展开。

```json
{
  "schema": "room-request/1", "game": "pp48", "client_version": "local-3",
  "template": "pp48.standard@1", "dealer": "uniform48@1", "format": {"hands": 8},
  "objective": "room_net", "budget": "pp.slow@1", "mode": "practice",
  "opponent": {"selection": "compatible_baseline"}
}
```

| 方法和路径 | 请求与结果 |
|---|---|
| GET /games/pp45/rule-catalog | 两个规则版本的目录，包含实体牌表、固定条款、时限、陪练与计分示例。 |
| GET /games/{game}/templates 或 /templates/{template} | 具体版本，`game` 选 `pp45` 或 `pp48`。模板、牌池与发牌器必须匹配。 |
| POST /register、POST /revoke、GET /me | 注册与注销沿用 v1。本人信息返回 `version`、`settings`、最近 100 个 `rooms` 和私有 `proposals`。改报名设置仍走 v1，会清除预览并取消未接受的房间。 |
| POST /rooms/preview | 返回 `READY`、展开的 `request`、`diff`、`offer_id`、`contract_hash`、`expires`、`units`、`track_id` 和 `binding_id` 等。核对注册版本，有效期 300 秒。预览不占局数，不发牌。 |
| POST /rooms | 带 `Idempotency-Key` 请求头，值为 1–64 个 ASCII 字母、数字、横线或下划线。正文仅传 `offer_id`、`contract_hash`、`client_version`。返回 201 和 `room_id`，此时为 `pending`，预留整房额度。原键原参数重试取原回执，换参数冲突。 |
| POST /rooms/{id}/accept 或 /decline | 接受时传 `contract_hash`、`client_version`。只在接受时登记整房新牌并抽首局先手与座位。重复接受按同一间房及确认单去重。拒绝发送 `{}`。 |
| GET /rooms/{id} 或 /rooms/{id}/events?after=N | 查本人快照或带公开增量的快照。`seq` 为整房行动序号，`revision` 为当前小局行动序号。可从 0 开始，之后用收到的 `seq` 续接。`room` 给出 `leader`、`previous_finisher`、`future_hands` 和 `scores_before`。不返回未来牌、发牌种子或他人的合法动作表。 |
| POST /rooms/{id}/actions | 从当前回合原样取 `hand_id`、`turn_id`、`revision`、`legal_hash`，加上合法动作 `index`。原回合原请求的重试返回原回执，跨局错用、动作表变化或改选均返回 409。随后 GET 读取新快照。局末自动续局。 |
| POST /rooms/{id}/forfeit 或 /review | 认输结束整房。终局后可登记复核，两者都发 `{}`。 |
| GET /rooms/{id}/replay | 仅本人终局后读取 `contract`、`result` 与 `frames`。`settlements` 逐局列出 `leader`、`finisher`、`remaining`、`shutout`、`bomb_points`、`net`。每局最后一帧为该局结束时的本座视角。 |
| POST /proposals、GET /proposals/{id} | 私密登记 `client_version`、`template`、`category`、`description`。类别为 `format/rules/scoring/dealer/objective` 之一，说明限一行 240 字。同一凭据相同内容去重，最多 8 份。仅登记供人工评审，不能作为开房凭证。请勿提交个人信息、代码或原始牌谱。 |

`view.hand_codes` 与本座牌面一一对应，`actions[].card_codes` 给出各动作使用的本座实体牌。相同点数优先消耗最小编码。决策仍提交动作编号。对方只见公开牌面，不见本座未出牌的编码。

主动请求 `mode=challenge` 和 `opponent.selection=champion` 时，当前没有经过整房验收的主力。可用基础陪练时返回 200 `PRACTICE_ONLY`，不发 `offer_id`。如愿意练习，须另选 `practice` 并重新预检。未知字段、不支持的计分或组合返回 422，`issues[].path` 定位到条款。凭据错误为 401，越权查询为 404，版本、有效期或状态冲突为 409，额度不足为 429，陪练不可用为 503。收到过期或版本错误时先核对已有房间，避免重复预留。

### 本地验证

在仓库根目录使用已装依赖的 Linux 或 macOS Python 3.12 环境。Node 20 及以上放在 PATH 中时，测试会把网页脚本连到临时回环擂台，核对 SDK 对齐、建房回执丢失重试、续打、复盘和切回单局。没有 Node 时跳过该项。用例使用临时数据库与测试策略，不启动训练。

```sh
python3 -B -m unittest evolution.test_room_cards evolution.test_rooms evolution.test_arena evolution.test_runtime evolution.test_ddz_arena evolution.test_gd_concurrency
node --check evolution/static/arena.js
```

## 数据和部署边界

- 单个 PP45 凭据在两个协议中合计最多一个待确认或进行中的挑战。滚动 24 小时按创建时的局数扣额，单局扣 1，连庄房扣 8 或 10，包含拒绝、过期和练习。PP45 同时最多 32 桌、每天最多 200 个注册和 2000 个小局。每分钟每个源地址最多 20 个注册请求和 1200 个其他请求，最多 16 个并发 HTTP 连接。服务端不产生第三方模型费用。
- 裁判原件在工作目录下 arena/private.sqlite3。发牌以独立随机标识进入共用防重登记，每局只允许一个外部座位，不安排同牌换座。已接受动作、下一行动人和回执在一个 SQLite 事务内写入。平台决策在事务外执行，重启后从保存的版本和动作恢复。时钟使用单调时间并核对持久化墙钟。停机期间到期的外部回合在重启时标为争议，不判参赛者超时。终局采用持久化待发记录，运行时按局号去重，失败 60 秒后重试。
- 公开战绩不授予研究或训练许可。运行时仅在研究授权且自然完赛时取得完整复算轨迹。训练另需 training=true。撤回训练授权将关闭研究收件箱中对应牌局的训练权限，撤回研究授权还会移除其中的动作、种子和座位，重复投递不能重新授权。裁判记录、已冻结计划、备份及衍生模型须由运营方另行隔离与追溯。示例未提供自动清除训练影响或数据保留期管理。
- 应用只监听回环地址。公网试运行通过 HTTPS 代理接入，入口对每个 IP 额外限制注册频率、请求速率和连接数。应用对来自同一代理的请求还会执行共享限流。站内邀约不外发消息。未提供多租户隔离、公开逐手直播或第三方身份核验。
