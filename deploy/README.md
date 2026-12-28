# PlayLemma 单机部署

在仓库根目录执行以下命令。默认由一个进程在 [127.0.0.1:8765](http://127.0.0.1:8765/) 提供三款游戏。同一浏览器保留会话后可以续练。macOS 也可以双击 [manage.command](../manage.command)，管理进程和学生网页各有独立端口。

```sh
./playlemma doctor pp45 guandan doudizhu --mode full
./playlemma up pp45 guandan doudizhu --mode full
./playlemma status
./playlemma smoke
./playlemma logs --tail 80
./playlemma down
```

**本机依赖**　使用 macOS 或 Linux 的 CPython 3.12、POSIX shell 和 `ps`。有 uv 时优先使用其本机 3.12。普通联网的 `up`、`install`、`pack`、`update` 可以让 uv 自动准备缺少的解释器。使用 `--offline` 或 `--config` 时需预装 3.12。默认无需 Docker。

| 组合 | 本机准备 | 实际验收 |
|---|---|---|
| 任意游戏的 `academy` | Python 标准库 | 读题、提交判分、检查讲解 |
| 掼蛋、斗地主的 `engine` 或 `full` | Python 标准库 | 运行所选游戏的真实策略和分析，完整版另查教学 |
| 包含跑得快的 `engine` 或 `full` | 需 `clang++`、`make`，自动在隔离环境安装 NumPy 2.3.5 | 在独立运行目录串行 `make -j1 build`，检查实际出牌、候选分析和适用的判分 |

PP45 每个本机运行版本只编译一次，保留编译器以满足引擎运行时检查。数值库的线程数固定为 1。安装器先读取 [requirements.txt](../requirements.txt)，再用 [requirements.lock](requirements.lock) 中的 CPython 3.12 wheel 摘要校验依赖。优先使用 uv，无 uv 时使用 venv 和 pip。源码归档、现有 Python 环境和其他服务不参与构建。

跑得快标准陪练需要跟随晋级时，在包含 pp45 的包上加 `--with-pp-inference`，仅增加经过清单校验的推理数据与推理代码。斗地主包自带本地模型读取器。三款标准桌只在设置对应发布路径时读取主力。

需要让教学牌桌跟随掼蛋擂台主力时，给包含 guandan 的打包命令加 `--with-gd-inference`。它只额外携带[冻结推理清单](gd_inference.json)列出的第一方源码、配置与权重。该组合的实战模式需要 clang++ 支持 C++20 以及 NumPy 2.3.5。默认独立教学包保持轻量，未配置晋级快照时仍可使用原有 Python 策略。服务器配置见[运维说明](../evolution/ops/README.md)。

## 安装与管理

```sh
./playlemma install guandan doudizhu --profile class-b --mode engine --port 8766
./playlemma up --profile class-b
./playlemma verify --profile class-b
./playlemma down --profile class-b

./playlemma up --config deploy/config.example.json --port 8767
./playlemma status --profile classroom --json
./playlemma down --profile classroom
```

- 首次不写游戏名默认选三款，导入包时默认选包中的游戏。已有部署省略游戏名会沿用当前组合。再次指定游戏名表示本次启用的完整列表。变更组合、模式或端口可能会重启进程。
- `--mode engine|academy|full` 默认 `full`，`--backend local|compose` 默认 `local`。服务端口可选 1024–65535。`--timeout` 分别控制就绪等待和冒烟请求，默认各 60 秒。配置示例见 [config.example.json](config.example.json)。另支持 `home`、`bundle`、`sha256`、`public_key`、`signature`。命令行优先于 JSON，未提供的模式、后端和端口沿用当前锁。
- `doctor` 检查处理器、内存上限、可用磁盘、端口、适用的工具链和文件摘要，列出内容大小与依赖。报告的字节数为所选运行文件的合计，不含镜像、解释器、编译产物和将来写入的数据。预检采用 512 MiB 内存、160 MiB 本机磁盘或 1 GiB 容器宿主磁盘的保守下限。实际镜像构建还需 Docker 存储空间。依赖下载与实际加载由 `install` 和 `up` 验证。
- `install` 只准备并锁定版本，`up` 会自动安装、启动并实测。再次 `up` 会校验已锁定文件并复用健康实例。进程只监听回环地址。端口被其他程序占用时换用 `--port`，管理器不会停止占用者。
- `status` 核验已登记的实例及 `/healthz` 的游戏、用途、版本，显示最近的冒烟结果。`smoke` 重新请求 `/api/smoke` 并用 `/api/catalog` 比对每款游戏的规则和组件摘要。`verify` 重新校验锁定文件、已编译的原生库及版本清单。`logs --tail 80` 查看当前部署的最近日志。
- 初次多游戏部署遇到单个游戏缺文件、PP45 构建失败或服务加载错误时，会尽量启动独立验证通过的游戏，明确报告失败项并返回退出码 2。共享代码损坏或整包校验失败会阻止安装。修复后重新 `up` 并写全游戏名。运行中某个引擎崩溃可能影响同进程的其他游戏，需要进程级隔离时分别使用不同 `--profile` 和端口。
- 默认目录为 `~/.local/share/playlemma/profiles/default/`。用 `--home PATH` 或 `PLAYLEMMA_HOME` 更换根目录。每个 profile 有独立进程锁、`lock.json`、`running.json`、`releases/`、`venvs/`、`data/playlemma.db`、`service.log` 和 `backups/`。同一 profile 的管理操作串行，不同 profile 可以并行。`down` 只停止此 profile 创建的实例，保留数据、备份、日志和已装版本。

## 更新与回滚

```sh
./playlemma update pp45
./playlemma rollback pp45
./playlemma update
./playlemma rollback
```

只选部分游戏时重组所选组件，保留其他组件和公共服务的摘要。选中全部游戏或省略游戏名时更新整套服务，整套回滚恢复上一套版本、游戏列表及配置。单项回滚使用该游戏上次被替换的版本。首次安装以及没有内容变化的更新不会凭空生成上一版。没有上一版会返回失败且保留现状。命令在切换成功后会启动目标版本。

升级前使用 SQLite 在线备份接口保存快照，在临时端口用数据副本启动候选版本，检查健康、真实冒烟、数据库一致性及已有学习表的结构和记录数。候选失败时旧实例继续服务。通过后短暂停止当前实例，在正式端口启动目标并复检。正式端口切换失败会尝试恢复先前的运行实例。回滚始终沿用当前数据目录，不会用旧备份覆盖后来的作答。此流程有短暂中断，不保证正在进行的 HTTP 请求不中断。涉及数据库结构变更时需要单独的迁移验证。

## 联网、离线和签名包

```sh
./playlemma pack pp45 guandan doudizhu --with-wheels -o /tmp/playlemma.tar.gz
# 将输出中的 sha256 通过可信渠道提供给部署者。以下变量由部署者设为已核对的值。
./playlemma verify --bundle /tmp/playlemma.tar.gz --sha256 "$DIGEST" --offline
./playlemma install --bundle /tmp/playlemma.tar.gz --sha256 "$DIGEST" --offline
./playlemma up --offline
./playlemma update --bundle "$HTTPS_URL" --sha256 "$NEW_DIGEST"
```

- `pack` 在可信源码机上运行。每个输出路径只能新建一次。只保留公共服务与网页、适配器、引擎、课程、指定游戏、根 Makefile 和 requirements.txt。PP45 以 [冻结清单](../projects/pp45/SHA256SUMS.json) 为准，取 320 份 .py/.hpp/.cpp 源码及 [七个模型和配置文件](artifacts.py)，另核对题库 manifest。排除 V14、实验产物、缓存、管理页面和学生记录。发布包根的 `release.json` 保存逐文件 SHA-256、`components` 和 `release`。内容相同的包具有相同摘要。
- 普通包不带 Python 依赖。教学模式及两款新游戏可用普通包离线启动。PP45 对弈离线新装时建议用 `--with-wheels`，打包机需有 Python 3.12 的 pip。已备好 wheel 时可用 `--offline --wheel-dir PATH`。也可直接复用已安装的匹配环境或 uv 有完整摘要的缓存。缺依赖时不会联网补装。
- 离线目标机只需复制可信的根 `playlemma`、同级 `deploy/` 目录、发布包和本机前置工具。发布包包含可执行代码，务必从独立可信渠道拿到 SHA-256 或发布者公钥。HTTPS 仅接受直链，拒绝跳转。导入时先验整个包，再拒绝目录穿越、链接、清单外文件和异常大小，最后复核每个文件及组件。压缩包和解包内容各限 256 MiB，最多 4096 个归档条目。
- 可选 OpenSSL 分离签名。打包机使用 `./playlemma pack --sign-key "$PRIVATE_KEY" -o /tmp/signed.tar.gz`。目标机运行 `./playlemma up --bundle /tmp/signed.tar.gz --public-key "$PUBLIC_KEY" --signature /tmp/signed.tar.gz.sig --offline`，也可同时指定 `--sha256`。私钥只留在发布端。示例签名包未带 wheel，PP45 离线新装应加 `--with-wheels`。版本切换由管理员显式发起，签名本身不提供时效性或防旧版本重放保证。

## Docker Compose

```sh
./playlemma doctor --profile docker-demo --backend compose --port 8768
./playlemma up pp45 guandan doudizhu --profile docker-demo --backend compose --port 8768
./playlemma down --profile docker-demo
./playlemma up --profile docker-demo --offline
```

管理 CLI 仍使用宿主 Python 3.12。需要本机 Unix socket、运行中的 Docker 和 Compose v2 或更高版本。首次构建使用 [Dockerfile](Dockerfile) 及仅含已校验文件的临时上下文。镜像保留 clang++，以镜像 ID 锁定。离线模式仅复用本机已构建且 ID 相符的镜像，无法用本机 wheel 包替代 Docker 基础镜像与系统包。

[compose.yaml](compose.yaml) 由 CLI 注入一次性项目名和实例标签，按当前 UID/GID 运行，容器内部监听 0.0.0.0，宿主机只发布 127.0.0.1。数据使用独立目录绑定挂载。默认上限为 1 CPU、1 GiB 内存和 128 个进程。停服核对容器归属，不清理其他项目、镜像或卷。

## Windows 工作站与 NVIDIA GPU

在 Windows 工作站的 PowerShell 中可以只读查看 `wsl --list --verbose` 和 `nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv`。CLI 的 Windows 路径为 WSL2 下的 Linux 环境，需已有 Python 3.12 和适用的工具链。建议将运行目录放在 WSL 的 Linux 文件系统，避免跨文件系统锁及符号链接差异。

```sh
# 在 Mac 上为 Linux x86_64 准备离线包
./playlemma pack --wheel-platform linux-x86_64 -o /tmp/playlemma-wsl2.tar.gz
# 在已备妥上述工具的 WSL2 环境内执行
./playlemma doctor --offline --bundle ./playlemma-wsl2.tar.gz --sha256 "$DIGEST" --json
./playlemma up --offline --bundle ./playlemma-wsl2.tar.gz --sha256 "$DIGEST"
```

另支持 `--wheel-platform linux-aarch64`。跨平台包面向 glibc Linux，原生库在目标机编译。预检在 PATH 或 `/usr/lib/wsl/lib` 查找 nvidia-smi，列出可读取的驱动和显存。WSL 下部分指标可能缺失。现有运行时使用 CPU，检测到显卡不会触发训练、传输模型或占用 GPU。当前机器上的高配显卡可留给独立训练与批量评测。

## 管理接口与回归验证

`--json` 将单个对象写到 stdout。状态包括 `empty`、`installed`、`running`、`stopped` 和 `unhealthy`。常用字段为 `profile`、`games`、`mode`、`port`、`backend`、`url`、`release`、`components`、`smoke`、`data_dir` 和本机 `pid`。错误返回 `ok: false` 和 `error`，部分成功另有 `failed` 字典。`logs` 返回日志文本，`doctor` 包含 `resources`。管理界面只需调用本机 CLI，学生服务没有进程控制路由。

```sh
PYTHON="$(uv python find --offline 3.12)"
"$PYTHON" -B -m unittest discover -s deploy -p 'test_*.py' -v
# 带 PP45 完整离线编译回归，目录中提供已下载的同平台 wheel
PLAYLEMMA_WHEEL_DIR=/path/to/wheels "$PYTHON" -B -m unittest discover -s deploy -p 'test_*.py' -v
```

测试使用临时副本、临时数据、随机回环端口和自签名测试证书。缺少 OpenSSL、Docker CLI 或 wheel 时相应测试会显式跳过。Compose 配置测试无需守护进程，不能代替运行镜像的验收。论文和开源实现的采用依据见 [调研记录](RESEARCH.md)。

## 独立算力实验

[离线实验和复验命令](experiments/README.md) 记录了三款游戏的独立牌局、跑得快的 GPU 枚举和历史条件抽样。实验目录不会进入应用发布包，启动服务不会触发这些任务。需要 Node.js 或 OpenCL 的项目仅限相应的实验。
