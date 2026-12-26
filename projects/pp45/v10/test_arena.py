"""Local stub-policy checks for V10 contest and timing evidence."""
from collections import Counter
from copy import deepcopy
from functools import lru_cache
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from pp45.engine import deal
from pp45.player import View
from v10 import arena, measure


def stub_make(config):
    def choose(v):
        if config.get("bad"):
            return True
        return len(v.actions)-1 if config.get("last") else 0
    return choose


class ArenaTests(unittest.TestCase):
    def test_full_contest_replay_resume_and_partial_tail(self):
        with TemporaryDirectory() as d, patch.object(arena,"_factory",side_effect=stub_make), \
                patch.object(arena,"_sources",return_value={"stub":"frozen"}):
            out=Path(d)
            report=arena.run(out,{},{"last":True},220000001,3,1)
            self.assertEqual((report["deals"],report["games"]),(3,6))
            self.assertTrue(report["replay"]["verified"])
            original=(out/"games.jsonl").read_bytes()
            first=original.splitlines(keepends=True)[0]
            (out/"games.jsonl").write_bytes(first+b'{"interrupted":')
            recovered=arena.run(out,{},{"last":True},220000001,3,1)
            self.assertEqual(original,(out/"games.jsonl").read_bytes())
            self.assertEqual(report,recovered)
            self.assertEqual(report,arena.replay(out))
            self.assertEqual(report,arena.run(out,{},{"last":True},220000001,3,1))
            rows=[json.loads(x) for x in original.splitlines()]
            self.assertEqual([g["seat"] for g in rows[0]],[0,1])
            self.assertEqual(rows[0][0]["first"],rows[0][1]["first"])

    def test_plan_corruption_and_illegal_policy_are_rejected(self):
        with TemporaryDirectory() as d, patch.object(arena,"_factory",side_effect=stub_make), \
                patch.object(arena,"_sources",return_value={"stub":"frozen"}):
            out=Path(d)/"good"
            arena.run(out,{},{"last":True},220000101,1,1)
            with self.assertRaises(ValueError):
                arena.run(out,{"different":1},{"last":True},220000101,1,1)
            rows=json.loads((out/"games.jsonl").read_text())
            rows[0]["score"]+=1
            (out/"games.jsonl").write_text(json.dumps(rows)+"\n")
            with self.assertRaises(ValueError):
                arena.replay(out)
            with self.assertRaises(ValueError):
                arena.run(Path(d)/"bad",{"bad":True},{"bad":True},220000102,1,1)

    def test_corpus_balanced_disjoint_and_tamper_checked(self):
        data=measure.corpus(221000001,2)
        measure.validate(data)
        regular=[r for r in data["positions"] if not r["forced"]]
        self.assertEqual(Counter(tuple(r["stratum"]) for r in regular),
                         Counter({k:2 for k in measure.STRATA}))
        self.assertEqual(len(data["positions"]),14)
        self.assertEqual(len({r["seed"] for r in data["positions"]}),14)
        bad=deepcopy(data)
        bad["positions"][0]["view"]["opp_n"]+=1
        with self.assertRaises(ValueError):
            measure.validate(bad)

    def test_native_alias_fails_before_measurement(self):
        class Continuation:
            def __init__(self,handle):self.lib=SimpleNamespace(_handle=handle)
        def action(handle):
            memo=Continuation(handle)
            return lambda v: memo.lib._handle
        with self.assertRaisesRegex(RuntimeError,"Shared native"):
            measure.assert_private_caches({"a":action(7)},Continuation(7))
        with self.assertRaisesRegex(RuntimeError,"Shared native"):
            measure.assert_private_caches({"a":action(7),"b":action(7)})
        self.assertEqual(measure.assert_private_caches({"a":action(8)},Continuation(7)),["V9","a"])

    def test_timing_reuses_corpus_and_clears_fast_cache(self):
        @lru_cache(maxsize=10)
        def sample(x):
            return x
        fake=SimpleNamespace(sample_hands=sample)
        def factory(config):
            def choose(v):
                # Every timed or warmup call must start with the separate fast cache clear.
                self.assertEqual(sample.cache_info().currsize,0)
                sample(3)
                return len(v.actions)-1 if config.get("last") else 0
            return choose
        with TemporaryDirectory() as d, patch.object(measure,"_factory",side_effect=factory), \
                patch.object(measure,"_sources",return_value={"stub":"frozen"}), \
                patch.dict(sys.modules,{"gpu.sample_fast":fake}):
            a=Path(d)/"a";b=Path(d)/"b"
            report=measure.measure({"A":{},"B":{"last":True}},222000001,1,a)
            self.assertEqual(report["measured_positions"],7)
            self.assertEqual(report["summary"]["A"]["nonforced"]["n"],6)
            self.assertEqual(report["summary"]["A"]["forced"]["n"],1)
            self.assertEqual(set(report["summary"]["A"]["strata"]),
                             {"/".join(k) for k in measure.STRATA})
            positions=[r["order"][0] for r in report["rows"]]
            self.assertLessEqual(abs(positions.count("A")-positions.count("B")),1)
            again=measure.measure({"A":{},"B":{"last":True}},222000001,1,b,
                                  corpus_path=a/"corpus.json")
            self.assertEqual(report["corpus_sha256"],again["corpus_sha256"])
            self.assertEqual([r["seed"] for r in report["rows"]],[r["seed"] for r in again["rows"]])
            json.dumps(report,allow_nan=False)
            with self.assertRaises(ValueError):
                measure.measure({"A":{}},222000001,1,a)


if __name__=="__main__":
    unittest.main()
