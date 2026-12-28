"""Host checks, isolated preparation and lifecycle of one managed service."""
import errno
import http.client
import json
import os
from pathlib import Path
import platform
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time

from artifacts import DEPLOY, GD_LOCK, LOCK, DIGEST, assemble, digest, read, sha, verify, write

HOST = "127.0.0.1"
RULES = {"pp45": "qsai2_pp45_v1", "guandan": "GD108-v1", "doudizhu": "DDZ54-call-v1"}
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
               "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")


class NativeUnavailable(RuntimeError):
    """Only a failure specific to PP45 may be isolated as such."""


def run(command, **options):
    proc = subprocess.run(command, capture_output=True, text=True, **options)
    if proc.returncode:
        message = (proc.stderr or proc.stdout).strip()[-2400:]
        raise RuntimeError(f"{command[0]} 运行失败\n{message}")
    return proc.stdout.strip()


def optional(command):
    try:
        return run(command, timeout=5)
    except (OSError, RuntimeError, subprocess.TimeoutExpired):
        return ""


def machine(home):
    ram = None
    cpu = platform.processor()
    if sys.platform == "darwin":
        ram = optional(["sysctl", "-n", "hw.memsize"])
        cpu = optional(["sysctl", "-n", "machdep.cpu.brand_string"]) or cpu
        features = optional(["sysctl", "-n", "machdep.cpu.features"]) or platform.machine()
    else:
        if hasattr(os, "sysconf"):
            ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        limit = Path("/sys/fs/cgroup/memory.max")
        if limit.is_file() and limit.read_text().strip().isdigit():
            ram = min(int(ram), int(limit.read_text()))
        features = ""
        if Path("/proc/cpuinfo").is_file():
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                field, _, value = line.partition(":")
                if field.strip() == "model name":
                    cpu = value.strip()
                if field.strip() in ("flags", "Features"):
                    features = value
                    break
    nvidia = shutil.which("nvidia-smi")
    if not nvidia and Path("/usr/lib/wsl/lib/nvidia-smi").is_file():
        nvidia = "/usr/lib/wsl/lib/nvidia-smi"
    gpus = []
    if nvidia:
        rows = optional([nvidia, "--query-gpu=name,driver_version,memory.total,memory.free",
                         "--format=csv,noheader,nounits"])
        for row in rows.splitlines():
            values = [v.strip() for v in row.split(",")]
            if len(values) == 4:
                gpus.append(dict(zip(("name", "driver", "total_mib", "free_mib"), values)))
    return dict(os=platform.system(), arch=platform.machine(), cpu=cpu, cpu_count=os.cpu_count(),
                simd=[s for s in ("avx", "avx2", "avx512f", "neon", "asimd", "arm64")
                      if s in features.lower().split()],
                memory_mib=int(ram) >> 20 if ram else None, disk_free_mib=shutil.disk_usage(home).free >> 20,
                python=platform.python_version(), uv=shutil.which("uv"), compiler=shutil.which("clang++"),
                make=shutil.which("make"), device="cpu", nvidia=gpus)


def check_docker_host():
    override = os.environ.get("DOCKER_HOST") if not os.environ.get("DOCKER_CONTEXT") else None
    endpoint = override or run(
        ["docker", "context", "inspect", "--format", "{{.Endpoints.docker.Host}}"], timeout=8)
    if not endpoint.startswith("unix://"):
        raise RuntimeError("只支持本机 Docker Unix socket，拒绝远端 Docker context")


def docker_info():
    check_docker_host()
    compose = run(["docker", "compose", "version", "--short"], timeout=8)
    arch, cores, memory = run(
        ["docker", "info", "--format", "{{.Architecture}} {{.NCPU}} {{.MemTotal}}"], timeout=10).split()
    return dict(arch=arch, cpu_count=int(cores), memory_mib=int(memory) >> 20, compose=compose)


def free_port(port=0, *, released_port=None):
    # macOS can retire a PID before the old listener has released its socket.
    # Only an immediately preceding, verified stop authorizes waiting on this port.
    deadline = time.monotonic() + (8 if port and port == released_port else 0)
    while True:
        try:
            with socket.socket() as sock:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind((HOST, port))
                sock.listen(1)
                return sock.getsockname()[1]
        except OSError as error:
            if error.errno == errno.EADDRINUSE and time.monotonic() < deadline:
                time.sleep(0.1)
                continue
            raise ValueError(f"端口 {HOST}:{port} 不可用，请指定 --port，不会停止现有服务") from error


def preflight(home, spec, check_port=True):
    info = machine(home)
    if check_port:
        free_port(spec["port"])
    if info["arch"] not in ("x86_64", "aarch64", "arm64"):
        raise ValueError(f"未锁定此架构的 CPython 3.12 wheel {info['arch']}")
    if spec["backend"] == "compose":
        info["docker"] = docker_info()
    elif needs_native(spec) and not (info["compiler"] and info["make"]):
        raise NativeUnavailable("PP45 本地部署需要 clang++ 和 make，macOS 安装 Command Line Tools")
    resources = info.get("docker", info)
    if resources["memory_mib"] is not None and resources["memory_mib"] < 512:
        raise ValueError("可用内存上限低于本版 512 MiB 预检下限")
    if info["disk_free_mib"] < (1024 if "docker" in info else 160):
        raise ValueError("部署目录磁盘空间不足，本机至少 160 MiB，容器至少 1 GiB")
    return info


def needs_native(spec):
    return "pp45" in spec["games"] and spec["mode"] != "academy"


def environment():
    env = os.environ.copy()
    for key in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "MAKEFLAGS", "MFLAGS", "MAKEFILES"):
        env.pop(key, None)
    env.update({k: "1" for k in THREAD_VARS}, PYTHONUNBUFFERED="1", PYTHONNOUSERSITE="1",
               PYTHONDONTWRITEBYTECODE="1", PIP_DISABLE_PIP_VERSION_CHECK="1")
    return env


def get_release(profile, version):
    if not DIGEST.fullmatch(version):
        raise ValueError("非法锁定版本")
    return profile / "releases" / version


def python_env(profile, app, offline):
    # Reuse only this profile's exact dependency set and local Python ABI.
    key = digest([sha(LOCK), sys.version, platform.machine()])
    venv = profile / "venvs" / key
    python = venv / "bin/python"
    check = [str(python), "-I", "-B", "-c",
             "import sys,numpy; assert sys.version_info[:2] == (3,12) and numpy.__version__ == '2.3.5'"]
    if not (venv / "ready").exists():
        env = environment()
        if offline:
            env["UV_OFFLINE"] = "1"
        uv = shutil.which("uv")
        if uv:
            run([uv, "venv", "--no-config", "--offline", "--allow-existing", "--python",
                 sys.executable, str(venv)], env=env)
            command = [uv, "pip", "install", "--no-config", "--python", str(python)]
        else:
            run([sys.executable, "-I", "-B", "-m", "venv", str(venv)], env=env)
            command = [str(python), "-I", "-B", "-m", "pip", "--isolated",
                       "--disable-pip-version-check", "install"]
        command += ["--only-binary", ":all:", "--no-deps", "--require-hashes", "-r", str(LOCK)]
        if (app / "wheels").is_dir():
            command += ["--no-index", "--find-links", str(app / "wheels")]
        elif offline and not uv:
            raise ValueError("离线 venv 缺少 numpy==2.3.5，请使用同平台 --with-wheels 包")
        try:
            run(command, env=env, timeout=240)
            run(check, env=env, timeout=30)
        except (RuntimeError, subprocess.TimeoutExpired) as error:
            raise RuntimeError(f"无法准备 numpy==2.3.5，可导入同平台 --with-wheels 包\n{error}") from error
        (venv / "ready").touch()
    else:
        run(check, env=environment(), timeout=30)
    return str(python)


def build_image(directory, parts, offline):
    marker = directory / "image.json"
    recipe = digest([sha(DEPLOY / "Dockerfile"), sha(LOCK)])
    if marker.exists():
        info = read(marker)
        image = info["image"]
        if info["recipe"] == recipe and optional(
                ["docker", "image", "inspect", "--format", "{{.Id}}", image]) == image:
            return image
    if offline:
        raise ValueError("无此版本的本机镜像，请先在线 install --backend compose")
    with tempfile.TemporaryDirectory(dir=directory) as temp:
        context = Path(temp)
        assemble(parts, context / "app")
        shutil.copyfile(LOCK, context / "requirements.lock")
        run(["docker", "build", "--iidfile", str(context / "image-id"), "-f", str(DEPLOY / "Dockerfile"),
             str(context)], timeout=1200)
        image = (context / "image-id").read_text().strip()
        if not image.startswith("sha256:") or not DIGEST.fullmatch(image[7:]):
            raise RuntimeError("Docker 未返回有效镜像摘要")
    write(marker, dict(image=image, recipe=recipe))
    return image


def prepare(profile, spec, parts, offline):
    directory = get_release(profile, spec["release"])
    app = directory / "app"
    if not app.exists():
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=directory) as temp:
            stage = Path(temp) / "app"
            assemble(parts, stage)
            verify(stage, spec["release"])
            stage.rename(app)
    else:
        verify(app, spec["release"])
    if spec["backend"] == "compose":
        return dict(image=build_image(directory, parts, offline))
    gd_models = (app / GD_LOCK).is_file() and spec["mode"] != "academy"
    if not needs_native(spec) and not gd_models:
        return dict(python=sys.executable)
    try:
        python = python_env(profile, app, offline)
        if not (directory / "native.json").exists():
            with (profile / "service.log").open("a") as log:
                if needs_native(spec):
                    print(f"make -j1 build · {spec['release']}", file=log, flush=True)
                    result = subprocess.run(["make", "-j1", "build", "PYTHON=" + python], cwd=app, env=environment(),
                                            stdout=log, stderr=log, timeout=600)
                    if result.returncode:
                        raise RuntimeError(f"PP45 编译失败，详见 {log.name}")
                if gd_models:
                    subprocess.run([python, "-B", "-m", "evolution.gd_native"], cwd=app, env=environment(),
                                   stdout=log, stderr=log, timeout=180, check=True)
            built = native_files(app)
            if not built:
                raise RuntimeError("未产生原生库")
            write(directory / "native.json", built)
        verify_native(directory)
        return dict(python=python)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        if gd_models:
            raise RuntimeError(f"含掼蛋推理模型的版本构建失败，详见 service.log。{error}") from error
        raise NativeUnavailable(str(error)) from error


def native_files(app):
    return {p.relative_to(app).as_posix(): sha(p) for p in app.rglob("*.so")}


def verify_native(directory):
    expected = read(directory / "native.json")
    if not expected or native_files(directory / "app") != expected:
        raise ValueError("原生库清单或 SHA-256 校验失败")


def compose(instance, *args, timeout=40):
    spec = instance["spec"]
    env = {k: v for k, v in os.environ.items() if not k.startswith("COMPOSE_")}
    env.update(PL_TOKEN=instance["token"], PL_IMAGE=instance["image"],
               PL_PORT=str(spec["port"]), PL_DATA=instance["data"], PL_MODE=spec["mode"],
               PL_USER=f"{os.getuid()}:{os.getgid()}", PL_GAMES=" ".join(spec["games"]))
    return run(["docker", "compose", "--env-file", os.devnull, "-p", "pl" + instance["token"],
                "-f", str(DEPLOY / "compose.yaml"), *args], env=env, timeout=timeout)


def container_ids(instance, include_stopped=False):
    check_docker_host()
    token = instance["token"]
    ids = run(["docker", "ps", *(["-a"] if include_stopped else []),
               "--filter", "label=com.docker.compose.project=pl" + token,
               "--format", '{{.ID}} {{.Label "playlemma.instance"}}'], timeout=8).splitlines()
    if any(not row.endswith(" " + token) for row in ids):
        raise RuntimeError("Compose 项目存在非本次创建的容器，拒绝管理")
    return ids


def alive(instance):
    if not instance:
        return False
    if instance["spec"]["backend"] == "compose":
        return bool(container_ids(instance))
    pid = instance["pid"]
    if type(pid) is not int or pid <= 1:
        return False
    try:
        # A stale PID must never be sufficient authority for a signal.
        if os.getpgid(pid) != pid:
            return False
        command = optional(["ps", "-ww", "-p", str(pid), "-o", "command="])
        return (" -m services.server " in command and
                command.endswith("--data-dir " + instance["alias"]) and
                instance["alias"].endswith("/" + instance["token"]))
    except ProcessLookupError:
        return False


def start(profile, spec, prepared, data, record, *, released_port=None):
    free_port(spec["port"], released_port=released_port)
    data.mkdir(exist_ok=True, parents=True)
    instance = dict(spec=spec, data=str(data), token=secrets.token_hex(16), **prepared)
    meta = read(get_release(profile, spec["release"]) / "app/release.json")
    instance["components"] = meta["components"]
    if spec["backend"] == "compose":
        if container_ids(instance, True):
            raise RuntimeError("Compose 项目名冲突")
        write(record, instance)
        compose(instance, "up", "--detach", "--no-build", "--pull", "never")
    else:
        # The command-line alias identifies this exact launch across PID reuse.
        link = profile / "instances" / instance["token"]
        link.parent.mkdir(exist_ok=True)
        link.symlink_to(data, target_is_directory=True)
        command = [prepared["python"], "-B", "-m", "services.server", "--host", HOST,
                   "--port", str(spec["port"]), "--games", *spec["games"],
                   "--mode", spec["mode"], "--data-dir", str(link)]
        try:
            with (profile / "service.log").open("a") as log:
                child = subprocess.Popen(command, cwd=get_release(profile, spec["release"]) / "app",
                                         env=environment(), stdin=subprocess.DEVNULL, stdout=log,
                                         stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
        except BaseException:
            link.unlink()
            raise
        instance.update(pid=child.pid, alias=str(link))
        try:
            write(record, instance)
        except BaseException:
            child.terminate()
            child.wait(timeout=5)
            link.unlink()
            raise
    return instance


def stop(profile, record):
    if not record.exists():
        return
    instance = read(record)
    released_port = None
    if instance["spec"]["backend"] == "compose":
        docker_info()
        if container_ids(instance, True):
            logs = compose(instance, "logs", "--no-color", "--tail", "200")
            with (profile / "service.log").open("a") as log:
                print(logs, file=log)
            compose(instance, "down", "--timeout", "10")
            released_port = instance["spec"]["port"]
    else:
        link = profile / "instances" / instance["token"]
        if str(link) != instance["alias"] or not link.is_symlink():
            raise RuntimeError("进程标识无效，拒绝停止")
        if alive(instance):
            try:
                os.kill(instance["pid"], signal.SIGTERM)
                released_port = instance["spec"]["port"]
            except ProcessLookupError:
                pass
            deadline = time.monotonic() + 10
            while alive(instance):
                if time.monotonic() > deadline:
                    raise RuntimeError("实例未正常退出，请查看日志")
                time.sleep(0.08)
        link.unlink()
    record.unlink()
    return released_port


def fetch(port, path, timeout):
    # Never send local checks through a system HTTP proxy.
    conn = http.client.HTTPConnection(HOST, port, timeout=timeout)
    try:
        conn.request("GET", path)
        response = conn.getresponse()
        result = json.loads(response.read(1 << 20))
        if response.status != 200 or not isinstance(result, dict):
            raise RuntimeError(f"{path} HTTP {response.status} {str(result)[:300]}")
        return result
    finally:
        conn.close()


def health(instance):
    spec = instance["spec"]
    status = fetch(spec["port"], "/healthz", 2)
    if (status.get("ok") is not True or status.get("games") != spec["games"]
            or status.get("mode") != spec["mode"] or status.get("release", spec["release"]) != spec["release"]):
        raise RuntimeError(f"/healthz 与锁定配置不一致 {status}")
    return status


def smoke(instance, timeout, wait=False):
    deadline = time.monotonic() + timeout
    while True:
        if not alive(instance):
            raise RuntimeError("服务进程已退出，请查看 logs")
        try:
            ready = health(instance)
            break
        except (OSError, http.client.HTTPException) as error:
            if not wait or time.monotonic() >= deadline:
                raise RuntimeError(f"健康检查失败 {error}") from error
            time.sleep(0.15)
    result = fetch(instance["spec"]["port"], "/api/smoke", timeout)
    games = result.get("games")
    if (result.get("ok") is not True or not isinstance(games, dict) or
            any(not isinstance(games.get(g), dict) or games[g].get("ok") is not True
                for g in instance["spec"]["games"])):
        raise RuntimeError(f"真实冒烟失败 {result}")
    # Real packaged services advertise their release and expose a game catalog.
    if "release" in ready:
        catalog = fetch(instance["spec"]["port"], "/api/catalog", timeout)
        declared = {item["id"]: item for item in catalog["games"]}
        if (catalog.get("release") != instance["spec"]["release"] or
                set(declared) != set(instance["spec"]["games"])):
            raise RuntimeError("游戏目录与锁定版本不一致")
        for game, info in declared.items():
            if info.get("rules") != RULES[game] or info.get("component") != instance["components"][game]:
                raise RuntimeError(f"{game} 的规则或组件摘要不一致")
            games[game]["rules"] = info["rules"]
    return result
