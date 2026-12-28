# 弈算经三款擂台单机运维

适用 Ubuntu 24.04、Python 3.12、Clang 和本地 SQLite。公网地址由主机上的 `/etc/playlemma/arena.env` 提供。以下主机操作使用管理员权限。擂台和研究进程以 `playlemma` 运行，教学牌桌使用独立的 `playlemma-table` 账号。两者均无登录权限。站点不提供远程管理接口。

## 查看运行状态

```sh
cd /opt/playlemma/current
readlink -f .
sha256sum -c --quiet SHA256SUMS
systemctl is-active nginx playlemma playlemma-tables playlemma-watch.timer playlemma-gd.timer playlemma-ddz.timer playlemma-renew.timer
systemctl list-timers --all 'playlemma-*'
journalctl -u playlemma-watch.service -n 30 --no-pager
runuser -u playlemma -- /opt/playlemma/venv/bin/python -B -m evolution status --home /var/lib/playlemma
```

- `playlemma.service` 提供网站和 API。它只监听回环 8787，限制为 2 核、2 GiB，故障后由 systemd 重启。Nginx 保留原始 Host 和 Origin，按 IP 限流，拒绝代理非站点域名。80 只用于 ACME 校验和 GET 跳转，HTTPS 用 8443，443 留给原有服务。
- `playlemma-watch.timer` 每 15 分钟尝试启动一次检查。任务为 oneshot，运行中显示 `activating`，不会并行叠加。每次至多邀请一位自愿报名且可约的对手。按来源检查 arXiv 和 GitHub 元数据，不执行下载的代码。
- 无完结记录时立即开始第一轮。此后距上轮结束满 24 小时、累计 2,000 局符合条件的新对战，或连续两窗表现退化均可触发。研究使用两个工作进程，CPU 总限额 175%，内存 3 GiB。每次运行预算一小时，到完整分片边界保存并暂停，下一次检查从原计划续跑。硬超时 90 分钟。出现 `paused` 表示正常暂停，出现 `failed` 应检查日志。
- 公开面板中标有“实验室”的轮次来自建站时的本机汇总。线上从独立第一轮开始。定时器通过 `--auto-promote` 对最新封存的正式轮次执行复核，全部通过则直接替换擂台新局主力，包括升级前已经开始的轮次。可在 `journalctl -u playlemma-watch.service` 查找 `promoted` 和对应报告。需要撤销时从当前发布目录以服务账号执行 `/opt/playlemma/venv/bin/python -B -m evolution rollback --home /var/lib/playlemma`。详见[运行规则](../RUNTIME.md)。

## 三款牌桌

`/play/` 反向代理到回环 8765，支持 `?game=pp45`、`?game=guandan` 和 `?game=doudizhu`。由 `playlemma-tables.service` 托管，提供对弈、分析、复盘和练习。三款游戏的标准陪练开桌时读取已发布快照，旧桌沿用开桌时的版本，分析和题库仍用各自的教学基线。浏览器使用签名的匿名会话。教学数据不参与擂台训练。

1. 在仓库根目录用 `./playlemma pack pp45 guandan doudizhu --offline --with-gd-inference --with-pp-inference --output <新文件路径> --json` 生成独立运行包。传输后比对归档摘要与 `release.json` 中的文件清单。只在 `/opt/playlemma/tables/releases/<版本>` 解包，按下文的缓存权限方式在最终路径以教学账号构建 PP45 的 `evolution.policies.prepare()` 和掼蛋原生库。收回写权限后检查实际对弈、复盘、练习和进度读回。
2. 以 `root:playlemma-table` 持有只读程序，`/opt/playlemma/tables/current` 指向已核验发布目录。数据单独保存在 `/var/lib/playlemma-tables`，目录权限 0700。此目录含会话密钥、私人对局与作答。备份时停教学服务，整体保留权限和隐藏文件。恢复时使用同一密钥。禁止导出浏览器凭据或将目录作为静态文件发布。
3. 配置 `playlemma-tables.service` 后执行 `systemctl daemon-reload` 和 `systemctl enable --now playlemma-tables`。切换 Nginx 前先用正确的 Host 检查内部 `/healthz`。公网只提供轻量健康检查，完整自检由运维在服务器本机使用临时数据目录调用 `App.smoke()`。

## 暂停、备份与恢复

创建 `/var/lib/playlemma/STOP` 即可让研究进程在下个检查点停下，网站继续提供对局。检查 `systemctl show playlemma-watch.service -p ActiveState -p Result` 并确认没有在跑的任务。要恢复，确认暂停原因已解除，移走自己创建的 STOP，再执行 `systemctl start --no-block playlemma-watch.service` 或等待定时器。

一致性备份需先暂停研究，等对局结束后短暂停止 `playlemma.service`，将整个 `/var/lib/playlemma` 连同所属用户、权限和当前发布标识保存到受限存储，再启动服务。备份包含私密牌局，禁止加入发行包、公开目录或仓库。恢复时先在独立目录还原同版程序和完整账本，逐个 SQLite 库运行 `PRAGMA integrity_check`，确认已完成轮次的复验结果、主力和当前进度。保留原目录，核验后再切换。不要把新发布的初始数据合并到已有账本。

## 构建与更新

1. 在仓库根目录使用已有 Python 3.12 和锁定的 NumPy 运行 `python -B -m evolution.ops.pack /受控目录/arena.tar.gz --home evolution/cache/field`。输出必须是新文件。核对归档摘要及文件列表。仅携带必要历史基准、模型、合成牌防重登记、已用检验序号和轮次摘要。不得携带参赛者数据库、登录凭据、主机配置或本机编译缓存。
2. 通过已验证的 SSH 通道传输，核对 SHA-256。在 `/opt/playlemma/releases/<发布标识>` 展开，用 `sha256sum -c --quiet SHA256SUMS` 复核。发布标识是清单文件 SHA-256 的前 16 位。使用 `/opt/playlemma/venv`，依赖用 `pip install --require-hashes -r deploy/requirements.lock` 安装。
3. 在新发布目录为 `projects/pp45/{compact,v11,v12,v13,gpu,challenge}/cache` 临时授予服务用户写权限。以该用户运行 `/opt/playlemma/venv/bin/python -B -c 'from evolution import policies; policies.prepare()'`，再将代码和编译产物收回到 `root:playlemma`，组可读、目录可进入，只有 `gpu/cache/evolution.lock` 设为 0660。用服务账号重试加载，并在临时目录运行单元测试。
4. 仅首次建站时，建立 0700、属主为服务账号的 `/var/lib/playlemma`，用该账号执行 `/opt/playlemma/venv/bin/python -B -m evolution.ops.bootstrap /var/lib/playlemma`。后续部署保留原账本。若有未完成轮次，协议、模型摘要和历史清单必须与原计划一致。
5. 在维护窗口暂停研究。将 `/opt/playlemma/current` 原子切换到已校验目录，按需安装本目录的 systemd 单元到 `/etc/systemd/system/`，运行 `systemctl daemon-reload`。确保 `arena.env` 中的 `PUBLIC_ORIGIN` 与浏览器的 HTTPS 来源完全一致，不带末尾斜杠。首次启用 `systemctl enable --now playlemma.service playlemma-watch.timer playlemma-gd.timer playlemma-ddz.timer playlemma-renew.timer`。更新时重启应用，再解除本次暂停。若应用启动失败，切回前一发布目录和对应单元，不要清空数据。
6. 从外网验证首页、榜单与客户端下载。按[客户端说明](../ARENA.md)打一局慢档私密练习，核对终局回放和公开榜，撤销测试凭据。

## HTTPS 与续期

首次签发先在 80 提供 `/.well-known/acme-challenge/`，根目录为 `/var/www/playlemma-acme`。使用支持 IP 证书的 Certbot、`--ip-address`、`--required-profile shortlived` 和证书名 `playlemma-ip`。签发后把 [Nginx 模板](arena.nginx) 的 `__PUBLIC_IP__` 替换为实际 IPv4，安装到 `/etc/nginx/conf.d/playlemma-acme.conf`，检查默认站点冲突，执行 `nginx -t` 后 reload。不要占用同机其他服务的端口。

短期 IP 证书由 `playlemma-renew.timer` 每六小时检查一次，成功更新后重载 Nginx。保留 80 的校验通道。可用以下命令查有效期并演练续期。

```sh
openssl x509 -in /etc/letsencrypt/live/playlemma-ip/cert.pem -noout -dates -ext subjectAltName
/opt/playlemma/acme/bin/certbot renew --cert-name playlemma-ip --dry-run --non-interactive --no-random-sleep-on-renew --run-deploy-hooks --deploy-hook "/usr/bin/systemctl reload nginx"
```

## 掼蛋独立赛道

[接入协议](../GD_ARENA.md) · [拟合](../GD_POLICY.md) · [独立验收](../GD_GATE.md)

- 擂台和跟随晋级的教学包都需要相同版本的 `deploy/gd_inference.json`、所列冻结文件和 C++20 工具链。分别在各自的新发行目录创建 `research/guandan/cache`，仅构建期间将该缓存交给相应服务用户。用该账号执行 `/opt/playlemma/venv/bin/python -B -m evolution.gd_native`，构建并试走 V8、V9、V10、V11。将目录与产物归还 root，组只读可访问，再以对应账号重复试走。两套服务都准备好后才恢复正式试验。模型或推理文件有变更时应另立版本，保留旧桌依赖。
- 生产单元 `PLAYLEMMA_GD_WORKERS=2`，两核上限，CPU 调度优先级低于对局服务。单次验收运行固定并发度，可配置 1 至 4，默认 1。主试验 A、B 和每个固定对手都写入独立封存文件。所有阶段按原计划完整复验。单元运行上限 45 分钟。若机器无法在该时间内完成一轮，应检查资源和日志，保留原计划与试验序号。
- 同一擂台进程提供 /guandan/ 与 /arena/gd/v1，数据位于站点私有目录下的 guandan。用环境变量 PLAYLEMMA_GD_DAILY 配置独立单凭据日额度，默认 240。两套协议、牌局和凭据独立。
- 首次设置先在服务器创建 playlemma 专属的 /var/lib/playlemma/guandan（0700）。另建 /var/lib/playlemma-gd-published，属主 playlemma，组 playlemma-table，模式 2750。只有当前教学策略 JSON 跨服务共享，原子写入后文件权限为 0640。使用下面的初始化命令后，核验教学账号可读快照。
- 将 playlemma-gd.service、playlemma-gd.timer 与教学单元配套安装，daemon-reload 后启用 timer。每五分钟检查一次，符合条件时才查新和训练。查新失败时仅使用已经归档且可用的内部研究线索。每轮只选一次，不按验收结果回头选候选。
- 站点 STOP 或 guandan/STOP 暂停研究，保留已分配的独立牌局和验收编号。恢复后校验封存输入并续跑。每代累计两次平台策略故障时在下一次调度检查尝试回退，手动回退用 rollback。不会将旧报告重复晋级。
- 备份时保留 guandan 内的数据库、训练目录和题材归档。恢复后重新运行 init 导出当前教学快照。查询教学服务的目录接口并与掼蛋榜单核对 policy_version 和 champion。不得对外发布私有工作目录。

```sh
cd /opt/playlemma/current
runuser -u playlemma -- env PLAYLEMMA_GD_CHAMPION=/var/lib/playlemma-gd-published/champion.json /opt/playlemma/venv/bin/python -B -m evolution.gd_cycle init --home /var/lib/playlemma
systemctl enable --now playlemma-gd.timer
systemctl start --no-block playlemma-gd.service
```

## 跑得快与斗地主主力同步

两个新发布目录与掼蛋目录同样使用 2750 和 setgid，仅跨服务共享 0640 的模型快照。部署前先初始化，教学账号只读。PP45 进程在正式发布和回滚后同步，watch 会修复中断的快照。未晋级的灰度版本不用于教学。斗地主定时器每五分钟检查一次，按 24 小时、200 局自然完赛或同一对手的异常窗口触发。流局计入局数，不计入败率窗口。连续两次平台故障在下次检查自动回退。站点或斗地主目录下的 STOP 可暂停训练。

```sh
cd /opt/playlemma/current
install -d -o playlemma -g playlemma -m 0700 /var/lib/playlemma/doudizhu
install -d -o playlemma -g playlemma-table -m 2750 /var/lib/playlemma-{pp,ddz}-published
runuser -u playlemma -- env PLAYLEMMA_PP_CHAMPION=/var/lib/playlemma-pp-published/champion.json /opt/playlemma/venv/bin/python -B -c 'from pathlib import Path; from evolution.pp_publish import publish; print(publish(Path("/var/lib/playlemma")))'
runuser -u playlemma -- env PLAYLEMMA_DDZ_CHAMPION=/var/lib/playlemma-ddz-published/champion.json /opt/playlemma/venv/bin/python -B -m evolution.ddz_cycle init --home /var/lib/playlemma
systemctl enable --now playlemma-ddz.timer
```

更新 nginx 注册限频规则以覆盖 `/arena/ddz/v1/register`。将新快照的环境变量和目录权限同步到擂台、教学、跑得快 watch 和斗地主训练单元。手动执行 `run`、`tick` 或 `rollback` 时沿用对应服务用户和所有环境变量。保留 `ddz.sqlite3`、`rounds/` 和 `radar/`，不得用新目录重置轮号。

每轮先核对双授权及裁判登记，最多抽取同代最近 64 局单座外部获胜局。52 副自博弈与开发、风格代理各 48 副分离。按对主力和代理的净分差 2 比 1 选出一个候选，同分用胜局积分率差。先封存候选再跑两批各 512 副新牌，并对固定 V1、V4.1 和上任中与现任不同的各版本分别验收 128 副。每副轮换三座。通过后重训、重选、复赛，三者一致且授权仍有效才能原子晋级。未通过则保留本轮记录和现任。详情见 [DDZ_GATE](../DDZ_GATE.md)。
