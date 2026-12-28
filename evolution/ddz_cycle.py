"""One bounded, restartable round of the three-seat DDZ54 league."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import secrets
from time import time

from projects.doudizhu.rules import VERSION, deal
from . import ROOT, absolute, ddz_gate as gate, ddz_policy as policy, publication, radar, store
from .ddz_arena import DAY, current, initialize, model_for, reserve, transaction

DEV = 48
VOLUME = 200
MAX_LOSSES = 64


class Stale(Exception):
    """A frozen plan, its authorization or its required inputs changed."""


def protocol():
    files = [f"evolution/ddz_{k}.py" for k in ("cycle", "arena", "gate", "policy")]
    files += ["projects/doudizhu/rules.py", "engines/doudizhu/compact.json"]
    files += [f"engines/doudizhu/{name}.py" for name in ("compact", "endplay", "player", "proof", "worlds")]
    return store.digest({p: sha256((ROOT / p).read_bytes()).hexdigest() for p in files})


def stopped(home):
    return (home / "STOP").exists() or (home.parent / "STOP").exists()


def publish(home):
    path = Path(os.environ.get("PLAYLEMMA_DDZ_CHAMPION", home / "champion.json"))
    with transaction(home, False) as db:
        version = current(db)["version"]
        model = model_for(db, version)
    publication.publish(path, dict(rules=VERSION, version=version, model=model))
    return version


def restore(db, automatic=False):
    leader = current(db)
    if not leader["previous"]:
        if not automatic:
            raise ValueError("没有可回退的斗地主主力")
        return False
    if automatic and db.execute(
        "SELECT count(*) FROM games WHERE generation=? AND status='platform_error'",
        (leader["generation"],),
    ).fetchone()[0] < 2:
        return False
    model_for(db, leader["previous"])
    db.execute("INSERT INTO releases VALUES(?,?,NULL,?,?,NULL)",
               (leader["generation"] + 1, leader["previous"], "fault" if automatic else "rollback", time()))
    db.execute("UPDATE rounds SET status='cancelled',ended=? WHERE status='running'", (time(),))
    return True


def trigger(db, generation):
    """Only decisive authorized games contribute to loss windows. Draws count for volume."""
    latest = db.execute(
        "SELECT generation,ended,plan FROM rounds WHERE status IN ('hold','promoted') ORDER BY id DESC LIMIT 1"
    ).fetchone()
    through = json.loads(latest["plan"])["through"] if latest and latest["generation"] == generation else 0
    consumed = {}
    for row in db.execute(
        """SELECT ended,json_extract(plan,'$.signal.owner') AS owner,
           json_extract(plan,'$.signal.cutoff') AS cutoff FROM rounds
           WHERE generation=? AND status='hold' AND reason IN ('absolute_loss','absolute_net') ORDER BY id""",
        (generation,),
    ):
        consumed[row["owner"]] = row
    volume, windows = 0, {}
    now = time()
    for owner, seq, net in db.execute(
        """SELECT g.owner,g.finish_seq,g.net FROM games g JOIN bots b ON b.id=g.owner
           WHERE g.generation=? AND b.research AND NOT g.practice AND g.status='complete'
           AND g.finish_seq IS NOT NULL AND g.net IS NOT NULL ORDER BY g.finish_seq""",
        (generation,),
    ):
        volume += seq > through
        prior = consumed.get(owner)
        if not net or prior and (seq <= prior["cutoff"] or now - prior["ended"] < DAY):
            continue
        windows.setdefault(owner, []).append((seq, net < 0, -net))
    for owner, rows in windows.items():
        if evidence := absolute.detect(rows):
            return dict(evidence, owner=owner)
    if latest and now - latest["ended"] < 3600:
        return None
    if volume >= VOLUME:
        return dict(reason="volume")
    if not latest or now - latest["ended"] >= DAY:
        return dict(reason="scheduled")


_LOSSES = """
    SELECT g.finish_seq,g.seed,g.seat,g.moves,g.net FROM games g
    JOIN bots b ON b.id=g.owner JOIN deals d ON d.seed=g.seed AND d.purpose='arena:'||g.id
    WHERE g.generation=? AND b.research AND b.training AND NOT g.practice AND g.mode='solo'
    AND g.status='complete' AND g.finish_seq IS NOT NULL AND g.net>0"""


def example(row):
    return dict(seed=row["seed"], seat=row["seat"], moves=json.loads(row["moves"]))


def anchors(db, leader):
    fixed = [policy.baseline(), policy.anchor()]
    if leader["previous"]:
        fixed.append(model_for(db, leader["previous"]))
    return {store.digest(m): m for m in fixed if store.digest(m) != leader["version"]}


def schedule(plan):
    yield "dev", DEV
    yield "spar", DEV
    yield "a", gate.FINAL_BATCH
    yield "b", gate.FINAL_BATCH
    for version in plan["anchors"]:
        yield "anchor-" + version, gate.ANCHOR_BATCH


def _plan(db, leader, signal, info):
    rid = db.execute("SELECT coalesce(max(id),0)+1 FROM rounds").fetchone()[0]
    workers = int(os.environ.get("PLAYLEMMA_DDZ_WORKERS", "1"))
    if not 1 <= workers <= 4:
        raise ValueError("PLAYLEMMA_DDZ_WORKERS must be in 1..4")
    rows = db.execute(_LOSSES + " ORDER BY (g.owner=?) DESC,g.finish_seq DESC LIMIT ?",
                      (leader["generation"], signal.get("owner"), MAX_LOSSES))
    external = [[r["finish_seq"], store.digest([example(r), r["net"]])] for r in rows]
    cards = [c for c in info["cards"] if c["eligible"] and c["knob"] in policy.FOCUS]
    card = cards[(rid - 1) % len(cards)] if cards else None
    excluded = db.execute("""SELECT version FROM releases UNION
        SELECT json_extract(report,'$.selected') FROM rounds WHERE generation=? AND status='hold'""",
                          (leader["generation"],))
    plan = dict(id=rid, generation=leader["generation"], parent=leader["version"], signal=signal,
                protocol=protocol(), seed=secrets.randbits(128), workers=workers, external=external,
                through=db.execute("SELECT coalesce(max(finish_seq),0) FROM games").fetchone()[0],
                excluded=[r[0] for r in excluded], anchors=list(anchors(db, leader)), draws={},
                focus=card["knob"] if card else None, card=card["id"] if card else None,
                radar=info["summary"])
    for tag, count in schedule(plan):
        plan["draws"][tag] = [reserve(db, f"{rid}:{tag}") for _ in range(count)]
    db.execute("""INSERT INTO rounds(id,generation,reason,status,started,plan)
                  VALUES(?,?,?,'running',?,?)""",
               (rid, plan["generation"], signal["reason"], time(), store.encoded(plan).decode()))
    return plan


def _check(db, plan):
    row = db.execute("SELECT status,plan FROM rounds WHERE id=?", (plan["id"],)).fetchone()
    leader = current(db)
    if (not row or row["status"] != "running" or json.loads(row["plan"]) != plan
            or leader["generation"] != plan["generation"] or leader["version"] != plan["parent"]
            or plan["protocol"] != protocol() or plan["anchors"] != list(anchors(db, leader))):
        raise Stale("round, protocol or champion changed")
    owner = plan["signal"].get("owner")
    if owner and not db.execute("SELECT 1 FROM bots WHERE id=? AND research", (owner,)).fetchone():
        raise Stale("research permission withdrawn")
    samples = []
    for seq, expected in plan["external"]:
        row = db.execute(_LOSSES + " AND g.finish_seq=?", (plan["generation"], seq)).fetchone()
        if not row or store.digest([example(row), row["net"]]) != expected:
            raise Stale("training consent withdrawn or record changed")
        samples.append(example(row))
    for tag, count in schedule(plan):
        rows = db.execute("SELECT seed FROM deals WHERE purpose=?", (f"{plan['id']}:{tag}",))
        if len(plan["draws"][tag]) != count or sorted(plan["draws"][tag]) != sorted(r[0] for r in rows):
            raise Stale("deal reservation changed")
    return model_for(db, plan["parent"]), samples, anchors(db, leader)


def _select(home, plan, parent, samples):
    models, stats, proxy = policy.fit(parent, samples, plan["seed"], scope=plan["focus"])
    options = {store.digest(m): m for m in models if store.digest(m) not in plan["excluded"]}
    ranking, development = {}, []
    for key, model in options.items():
        scores = []
        for tag, opponent in (("dev", parent), ("spar", proxy)):
            if stopped(home):
                raise InterruptedError()
            result = gate.evaluate(model, parent, opponent, plan["draws"][tag], workers=plan["workers"])
            scores.append([result[m]["mean"] for m in ("delta_net", "delta_win")])
            development.append({k: result[k] for k in
                                ("models", "digest", "deals", "delta_win", "delta_net", "delta_raw_net")})
        ranking[key] = [2 * x + y for x, y in zip(*scores)]
    selected = max(ranking, key=ranking.get) if ranking else plan["parent"]
    chosen = options.get(selected, parent)
    lock = store.digest([plan, models, proxy, development, chosen])
    return chosen, dict(id=plan["id"], selected=selected, family=chosen["schema"], focus=plan["focus"],
                        development=development, lock=lock, stats=stats, verified=False)


def _holdouts(home, plan, folder, chosen, parent, fixed, replay=None):
    batches = []
    opponents = {"a": parent, "b": parent, **{"anchor-" + k: m for k, m in fixed.items()}}
    for i, (tag, opponent) in enumerate(opponents.items()):
        if stopped(home):
            raise InterruptedError()
        path = folder / (tag + ".json")
        draws = plan["draws"][tag]
        if replay is None and path.exists():
            result = store.read(path)
        else:
            result = gate.evaluate(chosen, parent, opponent, draws, workers=plan["workers"])
            if replay is None:
                store.seal(path, result)
            elif not gate.same_result(replay[i], result):
                raise Stale("holdout replay changed")
        expected = dict(candidate=store.digest(chosen), incumbent=plan["parent"], opponent=store.digest(opponent))
        if (result["models"] != expected or result["deals"] != len(draws)
                or [r["id"] for r in result["rows"]] != [store.digest(sorted(deal(s).hands)) for s in draws]):
            raise Stale("holdout does not match plan")
        batches.append(result)
    return batches, gate.decide(*batches[:2], attempt=plan["id"], anchors=batches[2:],
                                expected_anchors=plan["anchors"])


def _evaluate(home, plan):
    with transaction(home, False) as db:
        parent, samples, fixed = _check(db, plan)
    chosen, report = _select(home, plan, parent, samples)
    if not report["development"]:
        report["verdict"] = dict(passed=False, reasons=["no distinct candidate"])
        return chosen, report
    folder = home / "rounds" / str(plan["id"])
    frozen = dict(lock=report["lock"], selected=chosen)
    store.seal(folder / "selection.json", frozen)
    batches, verdict = _holdouts(home, plan, folder, chosen, parent, fixed)
    report.update(verdict=verdict, batches=store.digest(batches))
    if verdict["passed"] is True:
        with transaction(home, False) as db:
            control, inputs, fixed = _check(db, plan)
        model, rerun = _select(home, plan, control, inputs)
        if (rerun["lock"] != report["lock"] or model != chosen
                or store.read(folder / "selection.json") != frozen):
            raise Stale("candidate refit or development selection changed")
        _, check = _holdouts(home, plan, folder, model, control, fixed, replay=batches)
        report.update(recheck=check, verified=check["passed"] is True)
    return chosen, report


def _finish(db, plan, chosen, report):
    _check(db, plan)
    if report["selected"] != store.digest(chosen) or report["id"] != plan["id"]:
        raise Stale("candidate changed")
    promote = (report["verified"] is True and report["verdict"]["passed"] is True
               and report["recheck"]["passed"] is True and report["selected"] not in plan["excluded"])
    if promote:
        policy.validate(chosen)
        db.execute("INSERT OR IGNORE INTO models VALUES(?,?)", (report["selected"], store.encoded(chosen).decode()))
        model_for(db, report["selected"])
        db.execute("INSERT INTO releases VALUES(?,?,?,?,?,?)",
                   (plan["generation"] + 1, report["selected"], plan["parent"], "verified", time(), plan["id"]))
    state = "promoted" if promote else "hold"
    pooled = report["verdict"].get("pooled", {})
    delta = {key: pooled.get("delta_" + key, {}).get("mean") for key in ("net", "raw_net", "win")}
    db.execute("UPDATE rounds SET status=?,ended=?,report=?,win_delta=?,net_delta=? WHERE id=?",
               (state, time(), store.encoded(report).decode(), delta["win"], delta["net"], plan["id"]))
    return state, delta


def run(home, *, force=False, online=False, rollback=False):
    """One bounded tick. Incomplete rounds retain the same plan, draws and attempt."""
    with store.coordinator(home):
        initialize(home)
        with transaction(home) as db:
            restored = restore(db, automatic=not rollback)
        version = publish(home)
        if restored:
            return dict(status="rollback", champion=version)
        if stopped(home):
            return dict(status="paused", champion=version)
        with transaction(home, False) as db:
            row = db.execute("SELECT plan FROM rounds WHERE status='running'").fetchone()
            leader = current(db)
            signal = dict(reason="manual") if force else trigger(db, leader["generation"])
            if not row and not signal:
                return dict(status="idle", champion=version)
        if row:
            plan = json.loads(row["plan"])
        else:
            info = radar.scan(home, online=online, game="doudizhu")
            if stopped(home):
                return dict(status="paused", champion=version)
            with transaction(home) as db:
                if not force:
                    signal = trigger(db, leader["generation"])
                    if not signal:
                        return dict(status="idle", champion=version)
                plan = _plan(db, leader, signal, info)
        rid = plan["id"]
        try:
            chosen, report = _evaluate(home, plan)
            with transaction(home) as db:
                if stopped(home):
                    raise InterruptedError()
                state, deltas = _finish(db, plan, chosen, report)
        except InterruptedError as exc:
            if exc.errno is not None or not stopped(home):
                raise
            return dict(id=rid, status="paused")
        except Exception as exc:
            state = "cancelled" if isinstance(exc, Stale) else "failed"
            with transaction(home) as db:
                db.execute(
                    "UPDATE rounds SET status=?,ended=? WHERE id=? AND status='running'",
                    (state, time(), rid),
                )
            if isinstance(exc, Stale):
                return dict(id=rid, status=state)
            raise
        return dict(
            status=state,
            id=rid,
            reason=plan["signal"]["reason"],
            champion=publish(home),
            delta=deltas,
            stats=report["stats"],
            focus=plan["focus"],
            radar=plan["radar"],
            family=report["family"],
            verified=report["verified"],
            reasons=report.get("recheck", report["verdict"])["reasons"],
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["init", "tick", "run", "rollback"])
    parser.add_argument("--home", type=Path, required=True, help="与 evolution serve 一致的站点目录")
    parser.add_argument("--online", action="store_true")
    args = parser.parse_args()
    home = args.home / "doudizhu"
    if args.action == "init":
        with store.coordinator(home):
            initialize(home)
            print(publish(home))
    else:
        print(
            json.dumps(
                run(
                    home,
                    force=args.action == "run",
                    online=args.online,
                    rollback=args.action == "rollback",
                ),
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
