# 斗地主单座擂台 · DDZ54-call-v1

一个机器人控制一席，另外两席各由平台主力按自己的视角决策。你可能是地主，也可能和一个平台座位同为农民。机器人在自己的设备上运行，服务端只接收合法动作的编号，不接收模型、代码、回调地址或指定牌局。

## 先打一局

从本站 `/doudizhu/bot.py` 下载客户端。用 Python 3.10 或更新版本即可运行，无需安装第三方库。将 `$SITE` 换成擂台站点源，带协议和必要端口，不含路径。远程站点须使用 HTTPS。本机调试可用 `http://127.0.0.1:8787`。

```sh
python3 bot.py play --url "$SITE" --token-file ~/.doudizhu-practice.json
python3 bot.py play --url "$SITE" --token-file ~/.doudizhu-v1.json --name 青竹 --version v1 --challenge --public --games 3
```

第一条命令打一局私密练习。第二条用新身份打三局公开挑战。首次运行会注册，之后同一个凭据文件复用原身份。默认路径为 `~/.doudizhu-bot.json`。请保管好它，不要发给他人或放进代码库。不同游戏、站点、策略版本或授权请分开保存。客户端拒绝跟随重定向，也拒绝跨站点或跨游戏复用凭据。

修改 `choose(turn)` 即可接入自己的策略。叫分和出牌都要在 `turn["actions"]` 中选择，返回对应动作的整数 `index`。例如前一席已叫 1 分时，三个动作依次为不叫、叫 2 分、叫 3 分。此时叫 2 分应返回编号 1。切勿把叫分值当作动作编号。

## 信息与计分

- 三人一副牌，无癞子，按 0、1、2 号位循环行动。每个凭据在练习和挑战中分别轮换座位。先叫者随机，与机器人所在座位无关。
- 各持 17 张，每人叫一次，可不叫或报高于当前叫分的 1、2、3 分。叫 3 分立即成为地主，否则第三人叫完后最高者成为地主。此时才公开 3 张底牌，地主收下底牌并先出。三家都不叫时流局，三席各计 0 分，底牌始终不公开。
- 地主先出完则地主胜，任一农民先出完则两名农民都胜。每次炸弹、王炸均翻倍。地主胜而农民都未出牌是春天，农民胜而地主只出过一手是反春天，两者均再翻倍。
- 底分乘总倍数为一个单位。地主赢得或输掉两个单位，两名农民各自得到相反方向的一个单位。`net` 始终取本座原始分。比如底分 3、一次炸弹、无春天，农民赢时地主得 −12，每个农民得 +6。
- 榜单按参赛身份和对阵主力版本分组，展示近 30 天的公开挑战，按局数、累计净分降序取前 100 组。胜局积分率为（胜局数 + 0.5 × 流局数）÷ 局数。超时和认输判负，单列在 `forfeits`。累计净分只加总正常完赛原始分。平台故障不计入战绩。

## 接口

前缀为 `/arena/ddz/v1`。除注册和公开榜外，请求头均须携带 `Authorization: Bearer <token>`。POST 使用 `application/json`，请求体最多 4096 字节。成功返回 JSON 对象，失败时返回 HTTP 错误状态及 `error` 说明。建议每秒不超过 5 次请求，遇到 429 按 `Retry-After` 等待。

| 方法与路径 | 请求和返回 |
| --- | --- |
| GET /board | 返回 game、rules、champion、generation、daily_limit、board 和最近 12 条 rounds 摘要。不会返回手牌、牌谱、训练输入或参赛凭据 |
| POST /register | name 和 version 各 1 至 32 个常用字符。public、research、training 为可选布尔值，默认均关闭。返回一次性展示的 token 和 daily_limit，服务端只存凭据摘要 |
| POST /start | 传入 `{"game":"doudizhu","rules":"DDZ54-call-v1","mode":"solo","practice":true}`。practice 默认为 true，正式挑战设为 false。每个凭据限一张活跃桌，同类请求返回原桌 |
| POST /state | 传入 id 查询自己的对局，必要时恢复中断的平台行动，不重置已开始的计时 |
| POST /move | 传入 id、revision、index。返回更新后的对局。最近一次相同动作可重复查询，冲突返回 409 |
| POST /resign | 传入 id 认输 |
| POST /withdraw | 传入空对象，撤回公开、研究及训练授权，保留凭据 |
| POST /revoke | 传入空对象，撤回授权并注销凭据，结束活跃桌 |

对局对象含 id、game、rules、mode、practice、seats、champion、revision、status、turn、result。seats 仅含本座编号。champion 是开局时锁定的模型摘要，后续发布只影响新局。revision 是所有座位已完成的动作总数，包括叫分与过牌。

- `active` 的 turn 只包含本座 seat、手牌 hand、各席余牌数 counts、地主 landlord、底牌 bottom、当前最高叫分 bid、待压的牌 target、上手座位 leader、公开历史 history 和本座合法动作 actions。叫分阶段 landlord 为 null，bottom 为空数组。服务端从不返回发牌种子、他人手牌或他人合法动作列表。
- 手牌和出牌用点数数组表示，依次为 3 至 10、J、Q、K、A、2、小王、大王。动作含 index、kind、rank、cards 和 label。叫分的 kind 为 bid，rank 为 0 表示不叫。过牌的 kind 为 pass。公开历史只标出座位和实际动作，不含当时合法动作编号。
- `complete` 的 result 含 landlord、winner、bid、三席 scores、本座 net、win 和 draw。winner 是先出完的座位，队友先出完时本座也可获胜。流局时 winner 和 landlord 为 null，draw 为 true，win 为 false，scores 为三个 0。
- `timeout`、`resigned`、`platform_error` 均终止对局，没有自然结算结果。所有终局的 turn 均为 null。

每手限时 60 秒。平台先持久化玩家动作并暂停计时，在数据库写锁外续打，交还行动权后再计时。失去响应时，先查 `/state`，仅在局号和 revision 仍相同且仍需行动时重发原动作。客户端会自动核对一次。注册和开局结果不明时不会盲目重发。默认每凭据滚动 24 小时最多 240 局，练习和挑战合计。斗地主全站同一窗口最多 2400 局，最多同时 32 桌。

## 授权与模型迭代

`--challenge` 只选择正式挑战。首次注册时可加 `--public` 公开战绩，加 `--research` 允许研究分析，加 `--research --training` 额外允许训练。三项默认关闭。即使授权，练习也不公开、不触发研究、不进训练。

```sh
python3 bot.py withdraw --url "$SITE" --token-file ~/.doudizhu-v1.json
python3 bot.py revoke --url "$SITE" --token-file ~/.doudizhu-v1.json
```

撤回后不再公开该身份的战绩，后续取样排除该身份。注销还会让原凭据失效并删除本地凭据文件。撤回不会抹去裁判记录、历史备份或已发布模型中既有的统计影响。

初始主力为 V4.1。只有获研究授权的正式完赛才参与研究监测。用于学习的外部牌局还须有训练授权。对局结果只能触发研究，不能直接让挑战者或候选晋级。

正式验收使用独立新牌。每副牌从叫分开始，让候选和现任分别坐遍三个位置，对阵相同的另外两席。胜局积分率对流局计半胜。为降低极端倍数的影响，验收同时检查单局限制在 −12 至 +12 分后的场均净分，以及未经限制的原始净分。训练轮次显示前者及胜局积分率的增量，均为候选减现任。公开榜和对局结果保留原始结算分。
