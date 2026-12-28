"""PlayLemma's local deployment CLI. No process controls are exposed to game clients."""
import argparse
from collections import deque
from contextlib import closing
import fcntl
import http.client
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import tarfile
import tempfile
import time

import artifacts as packages
import runtime
from artifacts import GAMES, read, write

COMMANDS = ("doctor", "pack", "verify", "install", "up", "status", "logs", "smoke",
            "update", "rollback", "down")
MODES = ("engine", "academy", "full")
BACKENDS = ("local", "compose")
FAILURES = (ValueError, OSError, RuntimeError, KeyError, TypeError, sqlite3.Error,
            subprocess.SubprocessError, tarfile.TarError, http.client.HTTPException, EOFError)


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def arguments():
    parser = Parser(prog="playlemma", description="安装、预检、管理和回滚本机三款棋牌服务",
                    allow_abbrev=False)
    parser.add_argument("cmd", choices=COMMANDS)
    parser.add_argument("games", nargs="*", metavar="GAME", help="pp45 guandan doudizhu")
    parser.add_argument("--config", help="部署参数 JSON，命令行参数优先")
    parser.add_argument("--profile", help="独立的实例、版本与数据目录")
    parser.add_argument("--home", help="部署根目录，也可设置 PLAYLEMMA_HOME")
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--backend", choices=BACKENDS)
    parser.add_argument("--port", type=int)
    parser.add_argument("--timeout", type=int, help="等待就绪和执行冒烟的秒数，默认各 60 秒")
    parser.add_argument("--offline", action="store_true", default=None)
    parser.add_argument("--bundle", help="导入本地 tar.gz 文件或 HTTPS 直链")
    parser.add_argument("--sha256", help="通过可信渠道获取的完整包摘要")
    parser.add_argument("--signature", help="本地签名文件")
    parser.add_argument("--public-key", help="可信发布者公钥 PEM")
    parser.add_argument("--output", "-o", help="pack 输出 tar.gz 路径")
    parser.add_argument("--sign-key", help="pack 的本地发布私钥 PEM")
    parser.add_argument("--with-wheels", action="store_true", help="pack 附带本平台 NumPy wheel")
    parser.add_argument("--with-pp-inference", action="store_true", help="pack 附带跑得快晋级策略的冻结推理文件")
    parser.add_argument("--with-gd-inference", action="store_true", help="pack 附带掼蛋晋级策略的冻结推理文件")
    parser.add_argument("--wheel-dir", help="pack 从此目录选择已下载并锁定的 wheel")
    parser.add_argument("--wheel-platform", choices=("linux-x86_64", "linux-aarch64"),
                        help="pack 为指定 glibc 平台准备 CPython 3.12 wheel，默认本机")
    parser.add_argument("--tail", type=int, default=80)
    parser.add_argument("--json", action="store_true", help="输出单个 JSON 对象")
    args = parser.parse_intermixed_args()
    if args.wheel_platform:
        args.with_wheels = True
    if args.config:
        config = read(Path(args.config).expanduser())
        fields = {"profile", "home", "mode", "backend", "port", "timeout", "offline", "games",
                  "bundle", "sha256", "signature", "public_key"}
        if not isinstance(config, dict) or set(config) - fields:
            raise ValueError(f"配置必须是 JSON 对象，可用字段 {', '.join(sorted(fields))}")
        for key, val in config.items():
            kind = {"games": list, "offline": bool, "port": int, "timeout": int}.get(key, str)
            if type(val) is not kind:
                raise ValueError(f"配置项 {key} 类型错误")
            if key == "games" and not val:
                raise ValueError("games 至少选择一款游戏")
            if key == "games" and args.cmd not in ("up", "install", "pack", "doctor"):
                continue
            if getattr(args, key) is None or (key == "games" and not args.games):
                setattr(args, key, val)
    args.home = Path(args.home or os.environ.get("PLAYLEMMA_HOME") or "~/.local/share/playlemma").expanduser()
    args.profile = args.profile or "default"
    args.timeout = 60 if args.timeout is None else args.timeout
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,47}", args.profile):
        raise ValueError("profile 仅支持字母、数字、点、横线和下划线")
    if args.mode is not None and args.mode not in MODES or args.backend is not None and args.backend not in BACKENDS:
        raise ValueError("mode 或 backend 无效")
    if args.port is not None and not 1024 <= args.port <= 65535:
        raise ValueError("端口需在 1024–65535 之间")
    if not 1 <= args.timeout <= 1200 or not 1 <= args.tail <= 5000:
        raise ValueError("timeout 允许 1–1200 秒，tail 允许 1–5000 行")
    if any(k not in GAMES for k in args.games) or len(set(args.games)) != len(args.games):
        raise ValueError("请使用不重复的游戏名 pp45 guandan doudizhu")
    if args.games and args.cmd in ("logs", "status", "smoke", "down", "verify"):
        raise ValueError(f"{args.cmd} 作用于整个 profile，请省略游戏名")
    if bool(args.signature) != bool(args.public_key):
        raise ValueError("验证签名需同时提供 --public-key 和 --signature")
    if (args.public_key or args.sha256) and not args.bundle:
        raise ValueError("验证包需要 --bundle")
    if args.cmd == "pack" and (not args.output or args.bundle):
        raise ValueError("pack 请指定 --output，输入为仓库源码")
    if args.cmd != "pack" and (args.output or args.sign_key or args.wheel_dir or args.with_wheels
                               or args.with_gd_inference or args.with_pp_inference):
        raise ValueError("打包参数只能用于 pack")
    return args


def pinned(profile, spec):
    directory = runtime.get_release(profile, spec["release"])
    return packages.verify(directory / "app", spec["release"])


def restore_components(profile, state, instance):
    """Upgrade an older running.json only after rechecking its original release."""
    if instance is None or "components" in instance:
        return
    spec = instance["spec"]
    components = packages.manifest(pinned(profile, spec))["components"]
    if (state.get("current", {}).get("release") == spec["release"]
            and state.get("components", components) != components):
        raise ValueError("旧运行记录的版本清单与锁定组件不一致")
    instance["components"] = components
    write(profile / "running.json", instance)


def plan(args, profile, state, temp):
    old = state.get("current", {})
    failed = {}
    if args.cmd in ("update", "rollback") and not old:
        raise ValueError("尚未安装，请先运行 up")
    if args.cmd in ("update", "rollback") and set(args.games) - set(old["games"]):
        raise ValueError("请先用 up 启用所选游戏")
    if args.cmd == "rollback" and (not args.games or set(args.games) == set(old["games"])):
        spec = state.get("previous")
        if not spec:
            raise ValueError("没有上一版，未更改当前服务")
        return spec.copy(), pinned(profile, spec), failed
    existing = pinned(profile, old) if old else {}
    incoming = None
    if args.bundle and args.cmd != "rollback":
        incoming = packages.unpack(args, temp)
    if args.cmd in ("update", "rollback"):
        games = old["games"]
    else:
        initial = [g for g in GAMES if g in incoming] if incoming else list(GAMES)
        games = args.games or old.get("games") or initial
    spec = dict(games=list(games), mode=args.mode or old.get("mode", "full"),
                backend=args.backend or old.get("backend", "local"), port=args.port or old.get("port", 8765))
    refresh = set(args.games or games) if args.cmd == "update" else set()
    if refresh == set(games):
        refresh.add("common")
    parts = {}
    for key in ["common", *games]:
        try:
            if args.cmd == "rollback" and key in args.games:
                previous = state.get("prior", {}).get(key)
                if not previous:
                    raise ValueError(f"{key} 没有可回滚的历史版本")
                parts[key] = pinned(profile, previous)[key]
            elif key in existing and key not in refresh:
                if incoming is not None and args.cmd != "update" and (
                        key not in incoming or incoming[key][1] != existing[key][1]):
                    raise ValueError("已有锁定版本，切换发布包请使用 update")
                parts[key] = existing[key]
            elif incoming is None:
                parts[key] = packages.from_tree(key)
            elif key in incoming:
                parts[key] = incoming[key]
            else:
                raise ValueError(f"发布包缺少游戏 {key}")
        except FAILURES as error:
            if key == "common" or old or args.cmd not in ("up", "install", "doctor"):
                raise
            failed[key] = str(error)
            spec["games"].remove(key)
    if not spec["games"]:
        raise ValueError(f"没有可安装的游戏 {failed}")
    spec["release"] = packages.manifest(parts)["release"]
    return spec, parts, failed


def next_state(old, spec, parts, smoke):
    current = old.get("current")
    result = old.copy()
    components = packages.manifest(parts)["components"]
    if current and current != spec:
        result["previous"] = current
        prior = old.get("prior", {}).copy()
        for game in current["games"]:
            if old["components"][game] != components.get(game):
                prior[game] = current
        result["prior"] = prior
    result.update(current=spec, components=components, smoke=smoke,
                  status="running" if smoke else "installed")
    return result


def status(profile, state, instance):
    result = dict(profile=profile.name, data_dir=str(profile / "data"), status="empty", games=[])
    if not state:
        return result
    spec = state["current"]
    result.update(spec, components=state["components"], smoke=state.get("smoke"),
                  url=f"http://127.0.0.1:{spec['port']}/", status=state["status"])
    if spec["backend"] == "compose":
        marker = runtime.get_release(profile, spec["release"]) / "image.json"
        if marker.is_file():
            result["image"] = read(marker)["image"]
    if instance:
        try:
            if instance["spec"] != spec or not runtime.alive(instance):
                raise RuntimeError("已登记的服务不在运行或与锁定配置不符")
            result["health"] = runtime.health(instance)
            result["pid"] = instance.get("pid")
            result["status"] = "running"
            if state.get("smoke") and not state["smoke"].get("ok"):
                result.update(status="unhealthy", ok=False, error=state["smoke"]["error"])
        except FAILURES as error:
            result.update(status="unhealthy", ok=False, error=str(error))
    elif state["status"] == "running":
        result.update(status="unhealthy", ok=False, error="运行记录丢失，请重新 up")
    return result


def backup(profile):
    source = profile / "data/playlemma.db"
    if not source.is_file():
        return None
    archives = profile / "backups"
    archives.mkdir(exist_ok=True)
    target = archives / f"{time.time_ns()}.db"
    with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as db, \
            closing(sqlite3.connect(target)) as out:
        db.backup(out)
        if out.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise ValueError(f"升级前数据库一致性检查失败 {target}")
    return target


def validate_snapshot(original, candidate):
    """The current server uses positional INSERT. Changes to these tables need a migration plan."""
    with closing(sqlite3.connect(original)) as before, closing(sqlite3.connect(candidate)) as after:
        if after.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise RuntimeError("候选版本数据库一致性检查失败")
        for table in ("attempts", "matches", "rounds"):
            schema = f"PRAGMA table_info({table})"
            columns = before.execute(schema).fetchall()
            if columns:
                count = f"SELECT COUNT(*) FROM {table}"
                if (columns != after.execute(schema).fetchall() or
                        before.execute(count).fetchone() != after.execute(count).fetchone()):
                    raise RuntimeError(f"候选版本改变了 {table} 的表结构或记录数，停止切换")


def probe(profile, spec, prepared, timeout, snapshot=None):
    """Candidate gets a copy. Neither a failed validation nor rollback rewinds student rows."""
    record = profile / "candidate.json"
    with tempfile.TemporaryDirectory(dir=profile) as scratch:
        data = Path(scratch)
        if snapshot:
            shutil.copyfile(snapshot, data / "playlemma.db")
        trial = dict(spec, port=runtime.free_port())
        try:
            instance = runtime.start(profile, trial, prepared, data, record)
            runtime.smoke(instance, timeout, wait=True)
            if snapshot:
                validate_snapshot(snapshot, data / "playlemma.db")
        finally:
            runtime.stop(profile, record)


def smoke_current(profile, state, instance, timeout):
    try:
        result = runtime.smoke(instance, timeout)
    except FAILURES as error:
        write(profile / "lock.json", dict(state, smoke=dict(ok=False, error=str(error))))
        raise
    return result


def activate(args, profile, state, spec, parts, prepared, instance):
    record = profile / "running.json"
    data = profile / "data"
    lock = profile / "lock.json"
    running = runtime.alive(instance)
    if running and instance["spec"] == spec:
        result = smoke_current(profile, state, instance, args.timeout)
        new = next_state(state, spec, parts, result)
        write(lock, new)
        return dict(status(profile, new, instance), reused=True)
    snapshot = None
    if ((state and (running or state["current"] != spec or state["status"] == "installed"))
            or (not state and (data / "playlemma.db").is_file())):
        snapshot = backup(profile)
        probe(profile, spec, prepared, args.timeout, snapshot)
    released_port = runtime.stop(profile, record)
    try:
        active = runtime.start(profile, spec, prepared, data, record, released_port=released_port)
        result = runtime.smoke(active, args.timeout, wait=True)
        new = next_state(state, spec, parts, result)
        write(lock, new)
    except BaseException as failure:
        candidate_port = runtime.stop(profile, record)
        if running:
            prior = {k: instance[k] for k in ("python", "image") if k in instance}
            old_port = instance["spec"]["port"]
            retry_port = old_port if old_port in (released_port, candidate_port) else None
            restored = runtime.start(profile, instance["spec"], prior, data, record, released_port=retry_port)
            runtime.smoke(restored, args.timeout, wait=True)
            raise RuntimeError(f"切换失败，原服务已恢复。{failure}") from failure
        raise
    response = status(profile, new, active)
    if snapshot:
        response["backup"] = str(snapshot)
    return response


def exclude(spec, parts, failed, game, reason):
    failed[game] = str(reason)
    spec["games"].remove(game)
    parts.pop(game)
    spec["release"] = packages.manifest(parts)["release"]


def deploy(args, profile, state, instance, temp):
    spec, parts, failed = plan(args, profile, state, temp)
    cold = not state and len(spec["games"]) > 1
    check_port = args.cmd != "install" and not (
        instance and instance["spec"]["port"] == spec["port"] and runtime.alive(instance))
    try:
        resources = runtime.preflight(profile, spec, check_port)
    except runtime.NativeUnavailable as error:
        if not cold:
            raise
        exclude(spec, parts, failed, "pp45", error)
        resources = runtime.preflight(profile, spec, check_port)
    if args.cmd == "doctor":
        size = sum((root / path).stat().st_size for root, files in parts.values() for path in files)
        result = dict(spec, resources=resources, bytes=size, components=packages.manifest(parts)["components"],
                      rules={game: runtime.RULES[game] for game in spec["games"]},
                      dependencies=["numpy==2.3.5", "clang++", "make"] if runtime.needs_native(spec) else [])
    else:
        if args.cmd == "install" and runtime.alive(instance):
            raise ValueError("服务已在运行，请使用 up 或 update")
        try:
            prepared = runtime.prepare(profile, spec, parts, args.offline)
        except runtime.NativeUnavailable as error:
            if not cold:
                raise
            exclude(spec, parts, failed, "pp45", error)
            prepared = runtime.prepare(profile, spec, parts, args.offline)
        if args.cmd == "install":
            new = next_state(state, spec, parts, None)
            write(profile / "lock.json", new)
            result = status(profile, new, None)
        else:
            try:
                result = activate(args, profile, state, spec, parts, prepared, instance)
            except FAILURES:
                # A server may reject the entire games list on one bad import.
                # Probe on separate ports and only enable independently passing games.
                if not cold or len(spec["games"]) == 1:
                    raise
                original = spec.copy()
                original["games"] = spec["games"].copy()
                for game in original["games"]:
                    try:
                        probe(profile, dict(original, games=[game]), prepared, args.timeout)
                    except FAILURES as error:
                        exclude(spec, parts, failed, game, error)
                if not spec["games"] or spec["games"] == original["games"]:
                    raise
                prepared = runtime.prepare(profile, spec, parts, args.offline)
                result = activate(args, profile, state, spec, parts, prepared, None)
    if failed:
        result.update(ok=False, failed=failed, error="部分游戏不可用，已保留通过检查的游戏")
    return result


def operation(args, profile, temp):
    lock = profile / "lock.json"
    record = profile / "running.json"
    state = read(lock) if lock.exists() else {}
    instance = read(record) if record.exists() else None
    if args.cmd in ("smoke", "up", "update", "rollback"):
        restore_components(profile, state, instance)
    if args.cmd == "status":
        return status(profile, state, instance)
    if args.cmd == "logs":
        log = profile / "service.log"
        if instance and instance["spec"]["backend"] == "compose":
            runtime.docker_info()
            return dict(logs=runtime.compose(instance, "logs", "--no-color", "--tail", str(args.tail)))
        if not log.is_file():
            return dict(logs="")
        with log.open(errors="replace") as stream:
            return dict(logs="".join(deque(stream, maxlen=args.tail)).rstrip())
    if args.cmd == "verify":
        if args.bundle:
            parts = packages.unpack(args, temp)
        elif state:
            parts = pinned(profile, state["current"])
            directory = runtime.get_release(profile, state["current"]["release"])
            if (directory / "native.json").is_file():
                runtime.verify_native(directory)
        else:
            raise ValueError("请先安装或提供 --bundle")
        meta = packages.manifest(parts)
        return dict(release=meta["release"], components=meta["components"], files=len(meta["files"]))
    if args.cmd == "smoke":
        if not runtime.alive(instance):
            raise ValueError("服务未启动")
        state["smoke"] = smoke_current(profile, state, instance, args.timeout)
        write(lock, state)
        return status(profile, state, instance)
    runtime.stop(profile, profile / "candidate.json")
    if args.cmd == "down":
        runtime.stop(profile, record)
        if state:
            state["status"] = "stopped"
            write(lock, state)
        return status(profile, state, None)
    return deploy(args, profile, state, instance, temp)


def execute(args):
    if args.cmd == "pack":
        with tempfile.TemporaryDirectory() as temp:
            return packages.pack(args, args.games or list(GAMES), Path(temp))
    profile = args.home.resolve() / "profiles" / args.profile
    profile.mkdir(exist_ok=True, parents=True)
    if profile.resolve() != profile:
        raise ValueError("profile 路径含符号链接")
    with (profile / "manager.lock").open("a") as mutex:
        fcntl.flock(mutex, fcntl.LOCK_EX)
        with tempfile.TemporaryDirectory(dir=profile) as temp:
            return operation(args, profile, Path(temp))


def main():
    os.umask(0o077)
    try:
        if sys.version_info[:2] != (3, 12):
            raise ValueError("需要 CPython 3.12")
        args = arguments()
        result = {"ok": True, **execute(args)}
    except FAILURES as exc:
        result = dict(ok=False, error=str(exc))
    if "--json" in sys.argv:
        print(json.dumps(result, ensure_ascii=False))
    elif "logs" in result:
        print(result["logs"])
    elif result.get("status"):
        print(result["status"], " ".join(result["games"]), result.get("mode", ""), result.get("backend", ""))
        if result["status"] == "running":
            print(result["url"])
        if result.get("release"):
            print("release", result["release"])
            print("data", result["data_dir"])
        if result.get("smoke") and result["status"] == "running":
            print("smoke", json.dumps(result["smoke"]["games"], ensure_ascii=False))
        if result.get("error"):
            print(result["error"], result.get("failed", ""), file=sys.stderr)
    elif result["ok"] or result.get("failed"):
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(result["error"], file=sys.stderr)
    return 0 if result["ok"] else (2 if result.get("failed") else 1)


if __name__ == "__main__":
    sys.exit(main())
