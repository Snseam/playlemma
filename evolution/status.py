"""Public, aggregate snapshots only. Exclude deal ids, raw timings, identity and training inputs."""
from .store import read


def summary(r):
    key = r["selected"]["key"]
    weighted = r["confirm"]["weighted"][key]
    d = r["dev_info"]
    verdict = r["verdict"]
    return dict(round=r["round"], trigger=r["trigger"], method=r["selected"]["name"],
                candidate=key, control=r["control"], focus=r["recipe"]["focus"],
                start=r["start"], end=r["end"], train=r["training"]["games"],
                dev=d["games"], deals=r["confirm"]["deals"],
                confirmation=sum(batch["games"] for batch in r["sizes"].values()),
                passed=verdict["passed"], failed_stats=sum(not t["passed"] for t in verdict["checks"].values()),
                failed_timing=sum(not ok for ok in verdict["timing_checks"].values()),
                **{m:weighted[m] for m in ("win", "net", "delta_win", "delta_net")})


def public(home, limit=12):
    done, pending = [], None
    for folder in sorted((home/"rounds").glob("[0-9]*"), reverse=True):
        if (folder/"done.json").exists():
            done.append(summary(read(folder/"report.json")))
            if len(done) >= limit:
                break
        elif (folder/"plan.json").exists():
            pending = int(folder.name)
    lab = home / "lab.json"
    if lab.is_file() and len(done) < limit:
        done.extend(dict(r, archived=True) for r in read(lab)[:limit-len(done)])
    return dict(rounds=done, pending=pending)
