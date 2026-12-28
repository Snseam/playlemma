"""PP45 自迭代联赛与开放擂台。所有命令默认使用同一份私有工作目录。"""
import argparse
import json
from pathlib import Path
import sys
from time import monotonic, sleep

from . import ROOT, arena, cycle, policies, radar, runtime, status, store, verify


def show(value):
    print(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2), flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--home", type=Path, default=ROOT/"evolution/cache/field")
    commands = p.add_subparsers(dest="command", required=True)

    def command(name, text):
        return commands.add_parser(name, help=text, parents=[common])
    for name, text in (("run", "主动迭代或续跑未完成轮次"), ("watch", "轮询阈值、定时任务及主动邀约")):
        cmd = command(name, text)
        cmd.add_argument("--jobs", type=int, default=4)
        cmd.add_argument("--seconds", type=int, default=3600, help="本次运行的墙钟预算，分片之间检查")
        cmd.add_argument("--rounds", type=int, default=1, help="至多完成的轮数")
        cmd.add_argument("--volume", type=int, default=2000)
        cmd.add_argument("--window", type=int, default=200)
        cmd.add_argument("--excess", type=float, default=.05)
        cmd.add_argument("--online", action="store_true", help="按资料源的水位查新")
        publication = cmd.add_mutually_exclusive_group()
        publication.add_argument("--auto-stage", action="store_true", help="全项通过并复核后允许 5%% 实验分流")
        publication.add_argument("--auto-promote", action="store_true", help="最新轮完整通过并复核后直接切换新局主力")
        for key, count in cycle.COUNTS.items():
            cmd.add_argument("--"+key, type=int, default=count, help="独立牌数")
        if name == "watch":
            cmd.add_argument("--interval", type=int, default=86400, help="距离上轮结束的秒数")
            cmd.add_argument("--poll", type=int, default=60)
            cmd.add_argument("--invites", type=int, default=0, help="每次检查主动邀请的最大人数")
            cmd.add_argument("--once", action="store_true")
    server = command("serve", "启动本地网站和 HTTP 对弈服务")
    server.add_argument("--port", type=int, default=8787)
    server.add_argument("--origin", help="同机反向代理使用的确切 HTTPS 源")
    invite = command("invite", "仅邀约已报名的机器人")
    invite.add_argument("--limit", type=int, default=1)
    scan = command("scan", "收集资料，默认离线")
    scan.add_argument("--online", action="store_true")
    check = command("verify", "逐局复算并校验发牌、制品、计时和验收")
    check.add_argument("--refit", action="store_true")
    check.add_argument("--rerun", type=int, default=0, help="额外重新调用策略的每阶段副数")
    command("status", "显示联赛摘要、现任、分流及服务健康")
    command("stage", "复核最新轮，只有通过者能进入灰度")
    command("rollback", "取消灰度或恢复上任主力")
    limits = command("configure", "设置下一次灰度的实测服务门槛")
    limits.add_argument("--max-ms", type=float, required=True)
    limits.add_argument("--max-error-rate", type=float, required=True)
    limits.add_argument("--window", type=int, required=True)
    limits.add_argument("--seconds", type=int, default=86400)
    limits.add_argument("--games", type=int, default=200)
    return p


def schedule(a, home):
    watch = a.command == "watch"
    def reconcile():
        from .pp_publish import publish
        promoted = verify.promote_latest(home)
        publish(home)  # Repair a snapshot after an interrupted release.
        if promoted:
            show(dict(promoted=promoted["champion"], previous=promoted["previous"],
                      release=promoted["release"], report=promoted["report_id"]))
    if not (1 <= a.seconds <= 86400 and 1 <= a.rounds <= 100):
        raise ValueError("轮数须在 1–100 内，时间上限 86400 秒")
    if watch and (a.poll < 1 or a.interval < 1 or not 0 <= a.invites <= 100):
        raise ValueError("调度参数无效")
    deadline = monotonic() + a.seconds
    remaining = a.rounds
    while remaining and monotonic() < deadline and not (home/"STOP").exists():
        if watch and a.invites:
            show(dict(invited=arena.invite(home, a.invites)["count"]))
        try:
            if a.auto_promote:
                reconcile()
            budget = deadline - monotonic()
            if budget <= 0:
                break
            runs = cycle.run(home, n=1 if watch or a.auto_promote else remaining, jobs=a.jobs,
                             seconds=budget, auto_stage=a.auto_stage, online=a.online,
                             counts={k:getattr(a, k) for k in cycle.COUNTS},
                             reason="scheduled" if watch else "active", interval=a.interval if watch else 0,
                             thresholds=dict(volume=a.volume, window=a.window, excess=a.excess))
            if a.auto_promote and runs:
                reconcile()
        except InterruptedError as error:
            # A planned checkpoint ends this timer tick cleanly. Real I/O and policy errors still fail.
            stopped = (home / "STOP").exists()
            if not watch or error.errno is not None or (not stopped and monotonic() < deadline):
                raise
            show(dict(paused="STOP" if stopped else "budget"))
            return
        show(dict(completed=[status.summary(r) for r in runs], champion=runtime.status(home)["champion"]))
        remaining -= len(runs)
        if not watch:
            if runs and remaining:
                continue
            break
        if a.once or not remaining:
            break
        wake = min(deadline, monotonic()+a.poll)
        while monotonic() < wake and not (home/"STOP").exists():
            sleep(max(0, min(1, wake-monotonic())))


def main():
    a = parser().parse_args()
    home = a.home.expanduser().resolve()
    if a.command in ("run", "watch"):
        schedule(a, home)
    elif a.command == "serve":
        policies.prepare()
        arena.serve(home, port=a.port, origin=a.origin)
    elif a.command == "invite":
        show(arena.invite(home, a.limit))
    elif a.command == "scan":
        info = radar.scan(home, online=a.online)
        info["cards"] = len(info["cards"])
        show(info)
    elif a.command == "verify":
        show(verify.verify(home, refit=a.refit, rerun=a.rerun))
    elif a.command == "status":
        show(dict(runtime=runtime.status(home), **status.public(home)))
    elif a.command == "configure":
        runtime.configure(home, max_ms=a.max_ms, max_error_rate=a.max_error_rate, window=a.window,
                          seconds=a.seconds, games=a.games)
        show(dict(configured=True))
    elif a.command == "stage":
        with store.coordinator(home):
            policies.prepare()
            folders = cycle.rounds(home)
            if not folders or not (folders[-1]/"done.json").exists():
                raise ValueError("没有已完成的最新验收")
            show(verify.release(home, folders[-1]))
    elif a.command == "rollback":
        runtime.rollback(home)
        show(runtime.status(home))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError, arena.Problem) as error:
        print(str(error), file=sys.stderr)
        sys.exit(1)
