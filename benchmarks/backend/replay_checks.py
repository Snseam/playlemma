"""Supplemental paired games and injected faults outside performance samples."""

import argparse
import json
import math
from contextlib import ExitStack, nullcontext
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from benchmarks.backend import doudizhu as ddz
from benchmarks.backend import gd_lookup_trial as lookup
from benchmarks.backend import gd_policy as gd
from benchmarks.backend import value_trial as pp
from benchmarks.backend.doudizhu import require
from benchmarks.backend.gd_lookup import LookupAdapter


def damage(predict):
    def invalid(self, rows):
        bad = list(rows)
        bad[-1] = (*bad[-1][:-1], math.nan)
        return predict(self, bad)

    return invalid


def dense_faults(library):
    from chalkstub.dense import NativeScorer, NativeTanh

    pp.model_hashes()
    results = {}
    for game in ("ddz", "net1", "net2"):
        state = ddz.rules.deal(55).step(3) if game == "ddz" else pp.deal(pp.SEEDS[0])
        model = NativeScorer if game == "ddz" else NativeTanh

        def choose(game=game, state=state):
            if game == "ddz":
                move = ddz.endplay.choose(state.actor())
                return move, ddz.api.play(state, move)
            view = pp.View.from_state(state)
            move, mode = pp.strategy.choose(view, game)
            require(mode == game, "forced fault probe")
            return move, state.play(view.actions[move])

        baseline = choose()
        rows = {}
        for case in ("missing", "damaged"):
            lib = library.with_name("missing.dylib") if case == "missing" else library
            if case == "missing":
                require(not lib.exists(), "missing-library fixture exists")
            if game == "ddz":
                probe = ddz.Scorer(lambda net, lib=lib: NativeScorer(lib, **net).predict)
                instrument = patch.object(ddz.compact, "predict", probe)
            else:
                pp.value.predictions.cache_clear()
                probe = pp.value_probe(lib)
                instrument = probe.instrument()
            fault = patch.object(model, "predict", damage(model.predict))
            with instrument, fault if case == "damaged" else nullcontext():
                require(choose() == baseline, "fallback changed the action or successor")
            pending = probe.pending if game == "ddz" else probe.checks
            require(not pending, "pending scores after fallback")
            hits = probe.calls if game == "ddz" else probe.calls["value"]
            require(probe.fallbacks == 1 and hits == 0 and choose() == baseline, "fault isolation")
            rows[case] = {"fallbacks": probe.fallbacks, "native_calls": hits, "action": baseline[0]}
        results[game] = rows
    return results


def pp_pairs(library, seeds):
    """Re-score the uncentered rows, then play both assignments to settlement."""
    pp.model_hashes()
    blocks = []
    for name in pp.NETWORKS:
        for first in seeds:
            traces = []
            for side in (0, 1):
                pp.value.predictions.cache_clear()
                probe = pp.value_probe(library)
                trace = sha256()
                scores = []
                wins = steps = used = 0
                for i in range(pp.DEALS):
                    state = pp.deal(first + i)
                    while state.winner is None:
                        view = pp.View.from_state(state)
                        index, mode = pp.strategy.choose(view, name)
                        original = state.play(view.actions[index])
                        with probe.instrument():
                            alt, kind = pp.strategy.choose(view, name)
                            candidate = state.play(view.actions[alt])
                        probe.verify(name, kind, view)
                        require((alt, kind, candidate) == (index, mode, original), "PP45 step")
                        use = state.turn == side
                        used += use and mode == name
                        state = candidate if use else original
                        steps += 1
                        trace.update(repr((i, mode, index, state)).encode())
                    require(sum(state.scores) == 0, "PP45 settlement")
                    scores.append(state.scores[side])
                    wins += state.winner == side
                require(not probe.fallbacks and probe.calls["value"] > 0 and used > 0, name)
                traces.append(
                    {
                        "side": side,
                        "steps": steps,
                        "native_calls": probe.calls["value"],
                        "verified_scores": probe.rows["value"],
                        "used": used,
                        "fallbacks": probe.fallbacks,
                        "trajectory_sha256": trace.hexdigest(),
                        "net": scores,
                        "wins": wins,
                    }
                )
            a, b = traces
            require(
                a["trajectory_sha256"] == b["trajectory_sha256"]
                and a["net"] == [-n for n in b["net"]]
                and a["wins"] + b["wins"] == pp.DEALS,
                "PP45 paired outcomes",
            )
            blocks.append({"name": name, "first": first, "sides": traces})
    return blocks


def gd_pairs(assets, library):
    """Swap the 0/2 and 1/3 teams. Count only one net result per team."""
    with TemporaryDirectory() as tmp, ExitStack() as stack:
        lookup.cache_at(stack, Path(tmp))
        rows, pins = gd.validate(assets)
        require(lookup.fingerprint(pins) == lookup.ASSETS, "GD assets")
        row = rows[0]
        require(row["id"] == lookup.CASES[0], "unexpected Actor")
        original, candidate = (gd._player(row, assets, pins) for _ in range(2))
        initial = gd.deal(lookup.FIRST[0], 2)
        control = gd.step(initial, (original,) * 2, row["config"])
        faults = {}
        for case in ("missing", "damaged"):
            lib = library.with_name("missing.dylib") if case == "missing" else library
            adapter = LookupAdapter(lib)
            if case == "damaged":
                moves = adapter.moves

                def broken(hand, *args, moves=moves):
                    return moves(b"\xff" + hand[1:], *args)

                adapter.moves = broken
            with adapter.active():
                gd.verify(control, gd.step(initial, (candidate,) * 2, row["config"]))
            require(adapter.fallbacks == 1 and adapter.move_calls == adapter.lookups == 0, case)
            gd.verify(control, gd.step(initial, (original,) * 2, row["config"]))
            faults[case] = {
                "fallbacks": adapter.fallbacks,
                "native_calls": 0,
                "action": control.action,
            }
        games = []
        for first in lookup.FIRST:
            for offset in range(lookup.DEALS):
                pair = []
                for side in (0, 1):
                    state = gd.deal(first + offset, 2 + offset)
                    adapter = LookupAdapter(library)
                    trace = sha256()
                    used = steps = 0
                    while state.turn is not None:
                        n = len(state.observe().moves)
                        a = gd.step(state, (original,) * 2, row["config"])
                        with adapter.active():
                            b = gd.step(state, (candidate,) * 2, row["config"])
                        gd.verify(a, b)
                        use = state.turn % 2 == side
                        used += use and n > 1
                        state = b.after if use else a.after
                        trace.update(repr((n, a.action, state)).encode())
                        steps += 1
                    require(
                        not adapter.fallbacks
                        and adapter.move_calls == steps
                        and adapter.lookups > 0
                        and sum(state.scores) == 0,
                        "GD execution",
                    )
                    pair.append(
                        {
                            "side": side,
                            "trace_sha256": trace.hexdigest(),
                            "net": state.scores[side],
                            "steps": steps,
                            "lookups": adapter.lookups,
                            "fallbacks": adapter.fallbacks,
                            "used": used,
                            "won": state.order[0] % 2 == side,
                        }
                    )
                a, b = pair
                require(
                    a["trace_sha256"] == b["trace_sha256"]
                    and a["net"] == -b["net"]
                    and a["won"] != b["won"],
                    "GD paired outcomes",
                )
                games.append({"seed": first + offset, "sides": pair})
        return {"id": row["id"], "faults": faults, "games": games}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--confirmation", action="store_true")
    args = parser.parse_args()
    if args.assets:
        result = gd_pairs(args.assets, args.library)
    else:
        result = {
            "faults": dense_faults(args.library),
            "pairs": pp_pairs(args.library, pp.CONFIRMATION if args.confirmation else pp.SEEDS),
        }
    print(json.dumps(result, sort_keys=True, allow_nan=False))
