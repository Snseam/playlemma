"""Reproduce the development tables from the verified deal and clock summaries."""
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent


def get(name):
    return json.loads((HERE/name).read_bytes())


def ci(m, win, diff):
    values = [m["mean"], *m["ci95"]]
    if win:
        a, b, c = [f"{100*v:+.3f}" if diff else f"{100*v:.3f}" for v in values]
    else:
        a, b, c = [f"{v:+.5f}" for v in values]
    return f"{a} [{b}, {c}]"


def main():
    checks = get("verified.json")
    data = {name:get(name+"/summary.json") for name in ("a","b")}
    print("| 批 | 对手 | 策略 | 胜率 % 及 95% 区间 | 场均净分及 95% 区间 |")
    print("|---|---|---|---:|---:|")
    for name, obj in data.items():
        for o, pair in obj["report"]["results"].items():
            for arm, label in (("paired","互补"), ("control","原 deep"), ("delta","配对差")):
                print(f'| {name.upper()} | {o} | {label} | {ci(pair[arm]["win"],True,arm=="delta")} | '
                      f'{ci(pair[arm]["net"],False,arm=="delta")} |')
    print("\n| 批 | 对手 | 胜负转好 / 转差 | 改分副数 | 普通分差 | 全关分差 | 炸弹分差 | 总净分差 |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for name, obj in data.items():
        for o, d in checks["score_breakdown"][name].items():
            print(f'| {name.upper()} | {o} | {d["improved"]} / {d["lost"]} | {d["score_changed"]} | '
                  f'{d["ordinary"]:+d} | {d["shutout"]:+d} | {d["bomb"]:+d} | '
                  f'{obj["report"]["results"][o]["delta"]["points"]:+d} |')
    print("\n| 批 | 运行时间 s | CPU s | 改选副数 | 每策略首手推演总数 |")
    print("|---|---:|---:|---:|---:|")
    for k,x in data.items():
        r = x["report"]
        print(f'| {k.upper()} | {x["wall_s"]:.2f} | {x["cpu_s"]:.2f} | {r["changed"]} | {r["opening_rollouts_each"]:,} |')
    clock = get("clock/summary.json")["report"]
    print("\n| 开局策略 | 平均 CPU ms | 平均墙钟 ms | 墙钟 P50 ms | 墙钟 P95 ms | 墙钟超过 20 ms |")
    print("|---|---:|---:|---:|---:|---:|")
    for k,x in clock["stats"].items():
        w = x["wall_ms"]
        print(f'| {k} | {x["cpu_ms"]["mean"]:.3f} | {w["mean"]:.3f} | {w["median"]:.3f} | {w["p95"]:.3f} | {w["over20"]} |')


if __name__ == "__main__":
    main()
