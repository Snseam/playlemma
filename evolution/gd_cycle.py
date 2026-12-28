"""Single-host GD108 coordinator. Public opponents can trigger research, never promotion."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import secrets
import tempfile
from time import time

from projects.guandan.game import RULES
from . import ROOT, absolute, gd_gate, gd_native, gd_policy, radar, store
from .gd_arena import DAY, current, initialize, model_for, reserve, transaction

VOLUME = 200
MAX_LOSSES = 64
DEV = 52
FINAL_BATCH = gd_gate.FINAL_BATCH
ANCHOR_BATCH = gd_gate.ANCHOR_BATCH
# Local interventions only. The feed chooses a family, never executable code or coefficients.
FOCUS = {
    "structure": {"groups_left", "one_group_left", "bomb_left", "shed_fraction", "last_single_power"},
    "partner": {"pass_friendly", "pass_after_exit", "gives_partner_length", "pass_after_partner_exit"},
    "guard": {"alternative"},
    "value": {"v2_score", "power", "bomb", "wild", "single_lead", "pass_urgent"},
}


class Stale(Exception):
    """A frozen plan lost its original consent or champion."""


def protocol():
    files = ["evolution/gd_" + name + ".py" for name in ("cycle", "arena", "gate", "policy", "native")]
    files += ["projects/guandan/game.py", "projects/guandan/cards.py"]
    files += [
        "engines/guandan/" + name + ".py"
        for name in ("policy", "search", "rerank", "tempo", "tempo_bounded", "structure", "endgame", "stage")
    ]
    gd_native.verify()
    files.append(gd_native.MANIFEST)
    return store.digest({p: sha256((ROOT / p).read_bytes()).hexdigest() for p in files})


def stopped(home):
    return (home / "STOP").exists() or (home.parent / "STOP").exists()


def publish(home):
    """Reconcile the read-only teaching copy after a restart or an interrupted export."""
    path = Path(os.environ.get("PLAYLEMMA_GD_CHAMPION", home / "champion.json"))
    with transaction(home, False) as db:
        leader = current(db)
        version = leader["version"]
        snapshot = dict(rules=RULES, version=version, model=model_for(db, version))
    payload = store.encoded(snapshot) + b"\n"
    if not path.exists() or path.read_bytes() != payload:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
            out.write(payload)
            out.flush()
            os.fchmod(out.fileno(), 0o640)
            os.fsync(out.fileno())
        os.replace(out.name, path)
    return version


def restore(db, automatic=False):
    row = current(db)
    if not row["previous"]:
        if automatic:
            return False
        raise ValueError("没有可回退的掼蛋主力")
    if automatic:
        errors = db.execute(
            """SELECT count(*) FROM games
            WHERE generation=? AND status='platform_error'""",
            (row["generation"],),
        ).fetchone()[0]
        if errors < 2:
            return False
    model_for(db, row["previous"])
    db.execute(
        "INSERT INTO releases VALUES(?,?,NULL,?,?,NULL)",
        (row["generation"] + 1, row["previous"], "fault" if automatic else "rollback", time()),
    )
    db.execute("UPDATE rounds SET status='cancelled',ended=? WHERE status='running'", (time(),))
    return True


def trigger(db, generation):
    """Consume independent completion windows per version, challenger and mode."""
    last = db.execute(
        """SELECT ended,plan,report FROM rounds WHERE generation=? AND status IN ('promoted','hold')
                         ORDER BY id DESC LIMIT 1""",
        (generation,),
    ).fetchone()
    cutoff = json.loads(last["plan"])["through"] if last else 0
    if last and last["report"]:
        prior = json.loads(last["report"])
        verdict = prior.get("recheck", prior["verdict"])
        if prior["family"] == gd_policy.TEMPO and any(" exceeds " in x for x in verdict["reasons"]):
            # Only one bounded retry for this generation. It must use fresh deals and
            # the next attempt's stricter statistical threshold, never reuse a win.
            if not db.execute(
                "SELECT 1 FROM rounds WHERE generation=? AND reason='timing'", (generation,)
            ).fetchone():
                return dict(reason="timing")
    groups = {}
    consumed = {}
    for item in db.execute(
        """SELECT ended,json_extract(plan,'$.signal.owner') AS owner,
              json_extract(plan,'$.signal.mode') AS mode,json_extract(plan,'$.signal.cutoff') AS cutoff
              FROM rounds WHERE generation=? AND status='hold'
              AND reason IN ('absolute_loss','absolute_net') ORDER BY id""",
        (generation,),
    ):
        consumed[item["owner"], item["mode"]] = item
    volume = 0
    for row in db.execute(
        """SELECT g.owner,g.mode,g.finish_seq,g.net FROM games g
            JOIN bots b ON b.id=g.owner WHERE g.generation=?
            AND b.research AND NOT g.practice AND g.status='complete' ORDER BY g.finish_seq""",
        (generation,),
    ):
        volume += int(row["finish_seq"] > cutoff)
        pair = row["owner"], row["mode"]
        prior = consumed.get(pair)
        if prior and (row["finish_seq"] <= prior["cutoff"] or time() - prior["ended"] < DAY):
            continue
        groups.setdefault(pair, []).append((row["finish_seq"], row["net"] < 0, -row["net"]))
    for (uid, mode), rows in groups.items():
        if evidence := absolute.detect(rows):
            return dict(evidence, owner=uid, mode=mode)
    if last and time() - last["ended"] < 3600:
        return None
    if volume >= VOLUME:
        return dict(reason="volume")
    latest = db.execute("SELECT max(ended) FROM rounds WHERE status IN ('hold','promoted')").fetchone()[0]
    if latest is None or time() - latest >= DAY:
        return dict(reason="scheduled")


def _examples(db, plan):
    samples = []
    for seq, expected in plan["external"]:
        item = db.execute(
            """SELECT g.* FROM games g JOIN bots b ON b.id=g.owner
            JOIN deals d ON d.seed=g.seed AND d.purpose='arena:'||g.id
            WHERE g.finish_seq=? AND g.generation=? AND b.research AND b.training
            AND g.net>0 AND g.mode='team' AND NOT g.practice AND g.status='complete'""",
            (seq, plan["generation"]),
        ).fetchone()
        if not item:
            raise Stale("training permission withdrawn")
        sample = dict(
            seed=item["seed"],
            level=item["level"],
            team=1 - item["seat"] % 2,
            moves=json.loads(item["moves"]),
        )
        if store.digest([sample, item["net"]]) != expected:
            raise Stale("training event changed")
        samples.append(sample)
    return samples


def _anchors(db, leader):
    """Permanent opponents plus the previous distinct champion, frozen before fitting."""
    fixed = [gd_policy.baseline(), gd_policy.challenger(bounded=True)]
    if leader["previous"]:
        fixed.append(model_for(db, leader["previous"]))
    return {store.digest(model): model for model in fixed if store.digest(model) != leader["version"]}


def _plan(db, leader, signal, info):
    rid = db.execute("SELECT coalesce(max(id),0)+1 FROM rounds").fetchone()[0]
    sequence = db.execute("SELECT coalesce(max(finish_seq),0) FROM games").fetchone()[0]
    external = []
    for r in db.execute(
        """SELECT g.* FROM games g JOIN bots b ON b.id=g.owner
        WHERE g.generation=? AND b.research AND b.training AND g.mode='team'
        AND NOT g.practice AND g.status='complete' AND g.net>0
        ORDER BY (g.owner=?) DESC,g.finish_seq DESC LIMIT ?""",
        (leader["generation"], signal.get("owner"), MAX_LOSSES),
    ):
        sample = dict(
            seed=r["seed"], level=r["level"], team=1 - r["seat"] % 2, moves=json.loads(r["moves"])
        )
        external.append([r["finish_seq"], store.digest([sample, r["net"]])])
    cards = [c for c in info["cards"] if c["eligible"] and c["knob"] in FOCUS]
    focus = cards[(rid - 1) % len(cards)] if cards else None
    attempted = [
        r[0]
        for r in db.execute(
            """SELECT json_extract(report,'$.selected') FROM rounds WHERE generation=?
           AND status='hold' AND report IS NOT NULL""",
            (leader["generation"],),
        )
    ]
    workers = int(os.environ.get("PLAYLEMMA_GD_WORKERS", "1"))
    if not 1 <= workers <= 4:
        raise ValueError("PLAYLEMMA_GD_WORKERS must be in 1..4")
    plan = dict(
        id=rid,
        generation=leader["generation"],
        parent=leader["version"],
        protocol=protocol(),
        signal=signal,
        through=sequence,
        external=external,
        attempted=attempted,
        released=[r[0] for r in db.execute("SELECT DISTINCT version FROM releases ORDER BY version")],
        workers=workers,
        anchors=[],
        seed=secrets.randbits(128),
        focus=focus["knob"] if focus else None,
        card=focus["id"] if focus else None,
        radar=info["summary"],
    )
    for tag, n in (("dev", DEV), ("spar", DEV), ("a", FINAL_BATCH), ("b", FINAL_BATCH)):
        plan[tag] = [[reserve(db, f"{rid}:{tag}", 2 + i % 13), 2 + i % 13] for i in range(n)]
    for version, model in _anchors(db, leader).items():
        tag = f"{rid}:anchor:{version}"
        draws = [[reserve(db, tag, 2 + i % 13), 2 + i % 13] for i in range(ANCHOR_BATCH)]
        plan["anchors"].append(dict(version=version, model=model, deals=draws))
    db.execute(
        """INSERT INTO rounds(id,generation,reason,status,started,plan)
               VALUES(?,?,?,'running',?,?)""",
        (rid, plan["generation"], signal["reason"], time(), store.encoded(plan).decode()),
    )
    return plan


def _check(db, plan):
    row = db.execute("SELECT plan,status FROM rounds WHERE id=?", (plan["id"],)).fetchone()
    leader = current(db)
    if (
        not row
        or row["status"] != "running"
        or json.loads(row["plan"]) != plan
        or leader["generation"] != plan["generation"]
        or leader["version"] != plan["parent"]
        or plan["protocol"] != protocol()
        or [(a["version"], a["model"]) for a in plan["anchors"]] != list(_anchors(db, leader).items())
    ):
        raise Stale("round, protocol or champion changed")
    if "owner" in plan["signal"]:
        if not db.execute(
            "SELECT 1 FROM bots WHERE id=? AND research", (plan["signal"]["owner"],)
        ).fetchone():
            raise Stale("research permission withdrawn")
    return model_for(db, plan["parent"]), _examples(db, plan)


def _train(parent, samples, plan):
    proposals, stats, proxy = gd_policy.fit(
        parent, samples, plan["seed"], scope=FOCUS[plan["focus"]] if plan["focus"] else None
    )
    if gd_policy.base_schema(parent["schema"]) == gd_policy.baseline()["schema"]:
        for bounded in (False, True):
            proposal = gd_policy.challenger(bounded)
            if store.digest(proposal) not in plan["attempted"]:
                proposals.append(proposal)
                break
    # These are the original, zero-intervention policies, not descendants of a
    # fitted parent. A promoted policy becomes a trainable base on the next tick.
    proposals.extend(dict(gd_policy.baseline(), schema=name) for name in gd_native.BASES)
    excluded = set(plan["attempted"]) | set(plan["released"]) | {plan["parent"]}
    proposals = list({store.digest(m): m for m in proposals if store.digest(m) not in excluded}.values())
    return proposals, stats, proxy


def _develop(home, plan, parent, proposals, proxy):
    results = []
    for model in proposals:
        if stopped(home):
            raise InterruptedError()
        results.append(
            (
                gd_gate.evaluate(model, parent, parent, plan["dev"], workers=plan["workers"]),
                gd_gate.evaluate(model, parent, proxy, plan["spar"], workers=plan["workers"]),
            )
        )

    def score(i):
        control, style = results[i]
        return tuple(2 * control[m]["mean"] + style[m]["mean"] for m in ("delta_net", "delta_win"))

    return max(range(len(results)), key=score), [x for pair in results for x in pair]


def _holdouts(home, plan, folder, chosen, parent, *, replay=None):
    """Seal the same fixed schedule across restarts, then replay it from scratch."""
    schedule = [(tag, parent, plan[tag]) for tag in ("a", "b")]
    schedule += [(f"anchor-{i}", a["model"], a["deals"]) for i, a in enumerate(plan["anchors"])]
    batches = []
    for i, (tag, opponent, draws) in enumerate(schedule):
        if stopped(home):
            raise InterruptedError()
        path = folder / (tag + ".json")
        if replay is None and path.exists():
            batch = store.read(path)
        else:
            batch = gd_gate.evaluate(chosen, parent, opponent, draws, workers=plan["workers"])
            if replay is None:
                store.seal(path, batch)
            elif not gd_gate.same_result(replay[i], batch):
                raise Stale(f"independent replay failed: {tag}")
        if batch["models"] != dict(candidate=store.digest(chosen), incumbent=plan["parent"],
                                  opponent=store.digest(opponent)) or batch["deals"] != len(draws):
            raise Stale(f"unexpected holdout: {tag}")
        batches.append(batch)
    verdict = gd_gate.decide(
        *batches[:2], attempt=plan["id"], anchors=batches[2:],
        expected_anchors=[a["version"] for a in plan["anchors"]],
    )
    return batches, verdict


def _evaluate(home, plan, parent, samples):
    proposals, stats, proxy = _train(parent, samples, plan)
    if not proposals:
        # Consume the triggering window once. No duplicate or fabricated challenger.
        report = dict(id=plan["id"], selected=plan["parent"], family=parent["schema"],
                      stats=stats, focus=plan["focus"], development=[], anchors=[], verified=False,
                      verdict=dict(passed=False, reasons=["no distinct candidate"]))
        return parent, report, dict(win=None, net=None)
    pick, development = _develop(home, plan, parent, proposals, proxy)
    chosen = proposals[pick]
    lock = store.digest([plan, chosen, proxy, pick, [r["digest"] for r in development]])
    folder = home / "rounds" / str(plan["id"])
    store.seal(folder / "selection.json", dict(lock=lock, selected=chosen))
    batches, verdict = _holdouts(home, plan, folder, chosen, parent)
    report = dict(
        id=plan["id"],
        selected=store.digest(chosen),
        lock=lock,
        stats=stats,
        family=chosen["schema"],
        development=[dict(net=x["delta_net"], win=x["delta_win"], models=x["models"],
                          deals=x["deals"], family=proposals[i // 2]["schema"])
                     for i, x in enumerate(development)],
        anchors=[dict(version=x["models"]["opponent"], deals=x["deals"], net=x["delta_net"],
                      win=x["delta_win"]) for x in batches[2:]],
        pick=pick,
        focus=plan["focus"],
        verdict=verdict,
        batches=store.digest(batches),
        verified=False,
    )
    if verdict["passed"] is True:
        # Do not trust a verdict on disk. Refit, select and replay every held-out deal.
        with transaction(home, False) as db:
            control, inputs = _check(db, plan)
        options, _, opponent = _train(control, inputs, plan)
        picked, dev = _develop(home, plan, control, options, opponent)
        if (
            picked != pick
            or options != proposals
            or opponent != proxy
            or not all(gd_gate.same_result(x, y) for x, y in zip(dev, development, strict=True))
            or store.read(folder / "selection.json") != dict(lock=lock, selected=chosen)
        ):
            raise Stale("candidate refit or development ranking changed")
        _, report["recheck"] = _holdouts(home, plan, folder, options[pick], control, replay=batches)
        report["verified"] = report["recheck"]["passed"] is True
    deltas = {name: sum(b["delta_" + name]["mean"] for b in batches[:2]) / 2 for name in ("net", "win")}
    return chosen, report, deltas


def _finish(db, plan, chosen, report, deltas):
    _check(db, plan)
    if report["selected"] != store.digest(chosen) or report["id"] != plan["id"]:
        raise Stale("candidate changed")
    promote = (
        report["verdict"]["passed"] is True
        and report["verified"] is True
        and report["recheck"]["passed"] is True
    )
    if promote:
        gd_policy.validate(chosen)
        db.execute(
            "INSERT OR IGNORE INTO models VALUES(?,?)",
            (report["selected"], store.encoded(chosen).decode()),
        )
        model_for(db, report["selected"])
        db.execute(
            "INSERT INTO releases VALUES(?,?,?,?,?,?)",
            (plan["generation"] + 1, report["selected"], plan["parent"], "verified", time(), plan["id"]),
        )
    state = "promoted" if promote else "hold"
    db.execute(
        """UPDATE rounds SET status=?,ended=?,report=?,win_delta=?,net_delta=? WHERE id=?""",
        (state, time(), store.encoded(report).decode(), deltas["win"], deltas["net"], plan["id"]),
    )
    return state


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
            info = radar.scan(home, online=online, game="guandan")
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
            with transaction(home, False) as db:
                parent, samples = _check(db, plan)
            chosen, report, deltas = _evaluate(home, plan, parent, samples)
            with transaction(home) as db:
                if stopped(home):
                    raise InterruptedError()
                state = _finish(db, plan, chosen, report, deltas)
        except InterruptedError:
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
    home = args.home / "guandan"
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
