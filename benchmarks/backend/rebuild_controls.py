"""Pipe to a clean archive's stdin to exercise the old and corrected entry points."""

import json
import math
import sys
from contextlib import nullcontext
from functools import partial
from hashlib import sha256
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
from unittest.mock import patch

from benchmarks.backend import coverage
from benchmarks.backend import doudizhu as ddz
from benchmarks.backend.doudizhu import require


def mutations():
    base = coverage.summary()
    outcomes = {}
    with TemporaryDirectory() as tmp:
        folder = copytree(coverage.RESULTS, Path(tmp) / "results")
        name = "ddz-v4.1-92001001.json"
        path = folder / name
        raw = path.read_bytes()
        for fault, mutate in (
            ("missing_sample", lambda r: r["timing"]["candidate"]["samples_ns"].pop()),
            (
                "p99",
                lambda r: r["timing"]["candidate"].update(
                    p99_ns=10 * r["timing"]["original"]["p99_ns"]
                ),
            ),
            ("limits", lambda r: r.update(limits={})),
            ("model", lambda r: r.update(model_sha256="0" * 64)),
            ("games", lambda r: r.update(games=[])),
        ):
            report = json.loads(raw)
            mutate(report)
            changed = json.dumps(report, sort_keys=True).encode()
            path.write_bytes(changed)
            digest = sha256(changed).hexdigest()
            require(digest != base["evidence_sha256"][name], "unchanged fixture")
            try:
                result = coverage.summary(folder)
            except ValueError as exc:
                require(name in str(exc), "unrelated report error")
                verdict = "rejected"
            else:
                require(
                    result["evidence_sha256"][name] == digest
                    and result["policies"] == base["policies"],
                    "classification changed",
                )
                verdict = "admitted"
            outcomes[fault] = {"sha256": digest, "result": verdict}
    return outcomes


def probe(library, fixed):
    from chalkstub.dense import NativeScorer, NativeTanh

    from benchmarks.backend import value_trial as pp

    pp.model_hashes()
    view = pp.View.from_state(pp.deal(92008001))
    original = pp.strategy.choose(view, "net1")
    require(original == (0, "net1") and len(view.actions) == 63, "wrong opening")
    outcomes = {}
    for name in ("net1", "net2", "v4", "v4.1") if fixed else ("net1",):
        model = NativeTanh if name.startswith("net") else NativeScorer
        initial = pp.deal(92008001) if model is NativeTanh else ddz.rules.deal(55).step(3)

        def choose(model=model, name=name, initial=initial):
            if model is NativeTanh:
                move, mode = pp.strategy.choose(view, name)
                require(mode == name, "unreached policy")
                return move, initial.play(view.actions[move])
            move = (
                ddz.endplay.choose(initial.actor())
                if name == "v4.1"
                else ddz.compact.choose(initial.actor())
            )
            return move, ddz.api.play(initial, move)

        baseline = choose()
        rows = {}
        for fault in ("missing", "damaged"):
            lib = library.with_name("missing.dylib") if fault == "missing" else library
            require(lib.exists() == (fault == "damaged"), "wrong fault fixture")
            if model is NativeTanh:
                pp.value.predictions.cache_clear()
                scorer = pp.value_probe(lib) if fixed else pp.Probe(partial(NativeTanh, lib), None)
                scope = scorer.instrument()
            else:
                scorer = ddz.Scorer(lambda net, lib=lib: NativeScorer(lib, **net).predict, name)
                scope = patch.object(ddz.compact, "predict", scorer)

            def corrupt(self, rows, predict=model.predict):
                damaged = list(rows)
                damaged[-1] = (*damaged[-1][:-1], math.nan)
                return predict(self, damaged)

            inject = patch.object(model, "predict", corrupt)
            try:
                with scope, inject if fault == "damaged" else nullcontext():
                    result = choose()
            except (ValueError, RuntimeError) as exc:
                expected = "DenseUnavailable" if fault == "missing" else "ValueError"
                require(not fixed and type(exc).__name__ == expected, "unexpected failure")
                rows[fault] = {"error": expected, "action": None}
            else:
                pending = scorer.checks if model is NativeTanh else scorer.pending
                require(not pending, "pending scores after fallback")
                hits = scorer.calls["value"] if model is NativeTanh else scorer.calls
                require(
                    fixed and result == baseline and scorer.fallbacks == 1 and hits == 0,
                    "fault was counted as native or changed the decision",
                )
                rows[fault] = {
                    "action": result[0],
                    "fallbacks": 1,
                    "native_calls": hits,
                }
            require(choose() == baseline, "observer survived shutdown")
        outcomes[name] = {"control": baseline[0], "restored": True, **rows}
    return outcomes


if __name__ == "__main__":
    mode, *args = sys.argv[1:]
    answer = mutations() if mode == "coverage" else probe(Path(args[0]), mode == "fixed")
    print(json.dumps(answer, sort_keys=True, indent=2))
