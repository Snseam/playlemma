"""Produce an offline manager and a locked three-game runtime, without any user data."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "manage.command", "playlemma",
    "manager/server.py", "manager/index.html", "manager/manager.css", "manager/manager.js",
    "deploy/cli.py", "deploy/artifacts.py", "deploy/runtime.py", "deploy/requirements.lock",
    "deploy/compose.yaml", "deploy/Dockerfile", "LICENSE", "THIRD_PARTY_NOTICES.md",
)
GUIDE = """弈算经 · 三款纸牌离线安装

请在与打包机相同的系统及处理器架构上解压，保留整个 PlayLemma 目录。
需要本机已有 Python 3.12，可用 uv 管理。跑得快对弈另需 clang++ 和 make。
离线包内含已锁定的 NumPy 安装文件，运行推理使用 CPU。

1. macOS 双击 manage.command。终端也可执行 ./manage.command。
2. 保留默认的三款游戏和本机进程，点击「一键部署」，启动后点「打开服务」。
3. 只做练习时可选「教学练习」。只装掼蛋和斗地主也无需编译。
4. 关闭管理终端后服务保留。「停止服务」会保留本机的牌局与进度。
5. 已有不同版本时，在管理页选择「更新所选游戏」才会切换。可回滚到上一版本。
   命令行在本目录执行 ./playlemma status、./playlemma smoke 或 ./playlemma down。

只在本机使用。本软件遵循 PlayLemma Non-Commercial + No-Claude License 1.0（见 LICENSE）。安装前请从可信来源核对整个 ZIP 的 SHA-256。
"""


def pack(output, wheel_dir=None):
    with tempfile.TemporaryDirectory() as temp:
        archive = Path(temp) / "playlemma.tar.gz"
        wheels = ["--offline", "--wheel-dir", str(wheel_dir.resolve())] if wheel_dir else ["--with-wheels"]
        result = subprocess.run([str(ROOT / "playlemma"), "pack", "--output", str(archive),
                                 "--json", *wheels], cwd=ROOT, stdout=subprocess.PIPE, text=True)
        meta = json.loads(result.stdout)
        if result.returncode or not meta.get("ok"):
            raise RuntimeError(meta.get("error", "打包失败"))
        with ZipFile(output, "x") as bundle:
            def add(name, data, method=ZIP_DEFLATED):
                entry = ZipInfo("PlayLemma/" + name)
                entry.create_system = 3
                entry.external_attr = (0o100755 if name in ("playlemma", "manage.command") else 0o100644) << 16
                bundle.writestr(entry, data, compress_type=method)

            for path in FILES:
                add(path, (ROOT / path).read_bytes())
            add("快速开始.txt", GUIDE)
            add("manager/bundle.sha256", meta["sha256"] + "\n")
            add(archive.name, archive.read_bytes(), ZIP_STORED)
    with output.open("rb") as stream:
        return dict(path=str(output), release=meta["release"],
                    sha256=hashlib.file_digest(stream, "sha256").hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", "-o", type=Path, required=True)
    parser.add_argument("--wheel-dir", type=Path)
    args = parser.parse_args()
    print(json.dumps(pack(args.output, args.wheel_dir), ensure_ascii=False, indent=2))
