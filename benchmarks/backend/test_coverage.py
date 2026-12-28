import json
import unittest
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory

from benchmarks.backend.coverage import RESULTS, summary


class EvidenceTests(unittest.TestCase):
    def test_all_registrations_have_an_explicit_disposition(self):
        report = summary()
        self.assertEqual(sum(report["counts"].values()), report["total"])
        self.assertEqual(report["production_replacements"], 0)
        self.assertEqual(report["counts"]["compact_replay"], 2)
        self.assertEqual(report["counts"]["root_scores"], 9)
        pure = report["policies"]["pp45/v12/pure"]
        self.assertEqual(pure["status"], "root_scores")
        self.assertEqual(pure["timing_gate"], "hold")
        self.assertEqual(
            pure["evidence"], ["arena.json", "pp45-root-trial.json", "pp45-root-repeat.json"]
        )
        v7 = report["policies"]["pp45/v7/default"]
        self.assertEqual(report["counts"]["shortlist_scores"], 1)
        self.assertEqual(v7["status"], "shortlist_scores")
        self.assertEqual(v7["timing_gate"], "hold")
        self.assertEqual(
            v7["evidence"], ["student.json", "pp45-v7-trial.json", "pp45-v7-repeat.json"]
        )
        self.assertEqual(report["counts"]["pass_search_returns"], 1)
        self.assertEqual(
            report["policies"]["pp45/phase2/v4plain"],
            {
                "status": "pass_search_returns",
                "evidence": ["phase2.json", "pp45-pass-control.json", "pp45-pass-trial.json"],
                "timing_gate": "hold",
            },
        )
        self.assertEqual(report["counts"]["v14_root_scores"], 2)
        for case in ("dev6", "dev6-packed"):
            self.assertEqual(
                report["policies"]["pp45/v14/" + case],
                {
                    "status": "v14_root_scores",
                    "evidence": [
                        "history.json",
                        "pp45-v14-control.json",
                        "pp45-v14-trial.json",
                        "pp45-v14-columns-control.json",
                        "pp45-v14-columns-trial.json",
                    ],
                    "column_timing_gate": "hold",
                    "timing_gate": "hold",
                },
            )
        self.assertNotIn("unchanged", report["counts"])
        self.assertEqual(report["counts"]["untested"], 13)

    def test_downgrade_cannot_count_as_a_replacement(self):
        with TemporaryDirectory() as tmp:
            name = "ddz-v4-92001001.json"
            trial = json.loads((RESULTS / name).read_bytes())
            trial["fallbacks"] = 1
            (Path(tmp) / name).write_text(json.dumps(trial))
            with self.assertRaisesRegex(ValueError, "ddz-v4"):
                summary(Path(tmp))

    def test_phase2_timing_cannot_use_a_shortened_batch(self):
        with TemporaryDirectory() as tmp:
            folder = copytree(RESULTS, Path(tmp) / "results")
            path = folder / "value.json"
            data = json.loads(path.read_bytes())
            data["trials"][0]["candidate"]["timing"]["samples_ns"].pop()
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "phase2"):
                summary(folder)

    def test_unverified_development_weights_do_not_count(self):
        with TemporaryDirectory() as tmp:
            folder = copytree(RESULTS, Path(tmp) / "results")
            path = folder / "history.json"
            data = json.loads(path.read_bytes())
            data["players"][0]["assets"] = {}
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "v11"):
                summary(folder)

    def test_reject_false_hits_and_changed_repetition(self):
        for name, key in (("compact.json", "pp45/v8"), ("initiative.json", "guandan/v7")):
            with self.subTest(name=name), TemporaryDirectory() as tmp:
                folder = copytree(RESULTS, Path(tmp) / "results")
                path = folder / name
                data = json.loads(path.read_bytes())
                if name == "compact.json":
                    data["players"][0]["native_batches"] = 1
                else:
                    data["repeat"][0]["games"][0]["trace_sha256"] = "a" * 64
                path.write_text(json.dumps(data))
                with self.assertRaisesRegex(ValueError, key):
                    summary(folder)

    def test_isolated_games_must_match_before_timing(self):
        with TemporaryDirectory() as tmp:
            folder = copytree(RESULTS, Path(tmp) / "results")
            path = folder / "initiative-trial.json"
            data = json.loads(path.read_bytes())
            data["trials"][0]["candidate"]["trace_sha256"] = "0" * 64
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "trace_sha256"):
                summary(folder)

    def test_fourth_round_rejects_incomplete_or_inflated_evidence(self):
        cases = (
            ("student", "pp45/v7", lambda d: d["players"][2].update(coverage="partial")),
            ("student", "pp45/v5", lambda d: d["players"][0].update(assets={})),
            ("continuation", "pp45/v9", lambda d: d["players"][1]["games"].pop()),
            ("continuation", "pp45/v10", lambda d: d["players"][3]["images_sha256"].pop("sampler")),
            ("choices", "pp45/phase2", lambda d: d["trials"][0].update(native_calls=0)),
            ("choices", "guandan", lambda d: d["trials"][4]["candidate"].update(p99_ns=0)),
            ("gd-policy", "guandan/v8", lambda d: d["trials"][3]["native_ns"].pop()),
            ("gd-policy", "guandan/v9", lambda d: d["trials"][-1]["timing_ns"]["original"].pop()),
            ("gd-policy", "gd-policy", lambda d: d["trials"].pop()),
        )
        for group, key, change in cases:
            with self.subTest(group=group, key=key), TemporaryDirectory() as tmp:
                folder = copytree(RESULTS, Path(tmp) / "results")
                path = folder / (group + ".json")
                data = json.loads(path.read_bytes())
                change(data)
                path.write_text(json.dumps(data))
                with self.assertRaisesRegex(ValueError, key):
                    summary(folder)

    def test_external_weights_execution_and_control_paths_are_distinct(self):
        cases = (
            ("danzero", "guandan", lambda r: r["trials"][0].update(assets={})),
            (
                "danzero",
                "guandan",
                lambda r: r["trials"][0]["games"][0].update(guard_corrections=1),
            ),
            ("hd-choice", "doudizhu", lambda r: r["trials"][0].update(native_calls=0)),
            ("hd-choice", "doudizhu", lambda r: r["trials"][-1].update(contract="fixed")),
            ("hd-choice", "hd-choice", lambda r: r.update(gaps=["missing"])),
            ("dz-choice", "doudizhu", lambda r: r["trials"][-1].update(model_calls={})),
            ("dz-choice", "doudizhu", lambda r: r["trials"][-1]["games"][0].update(plan_checks=0)),
            ("dz-choice", "doudizhu", lambda r: r["trials"][0]["native_ns"].pop()),
        )
        for name, key, edit in cases:
            with self.subTest(name=name, key=key), TemporaryDirectory() as tmp:
                folder = copytree(RESULTS, Path(tmp) / "results")
                path = folder / (name + ".json")
                data = json.loads(path.read_bytes())
                edit(data)
                path.write_text(json.dumps(data))
                with self.assertRaisesRegex(ValueError, key):
                    summary(folder)

    def test_targeted_replay_requires_both_branches_and_first_guard_hit(self):
        for edit in (
            lambda r: r["guard_screen"][0].update(guard_corrections=1),
            lambda r: r["guard_screen"].pop(),
            lambda r: r["trials"][0]["games"][0].update(plan_actions=0),
            lambda r: r["trials"][1]["games"][0].update(guard_corrections=0),
        ):
            with TemporaryDirectory() as tmp:
                folder = copytree(RESULTS, Path(tmp) / "results")
                path = folder / "endings.json"
                data = json.loads(path.read_bytes())
                edit(data)
                path.write_text(json.dumps(data))
                with self.assertRaisesRegex(ValueError, "endings"):
                    summary(folder)
