import json
import unittest
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
from unittest.mock import patch

from benchmarks.backend import evidence, pass_trial, v14_column_trial, v14_trial
from benchmarks.backend.coverage import RESULTS, summary


class EvidenceTests(unittest.TestCase):
    def test_historical_and_live_trials_require_their_own_sources(self):
        for module, name in (
            (pass_trial, "pp45-pass-trial.json"),
            (v14_trial, "pp45-v14-trial.json"),
            (v14_column_trial, "pp45-v14-columns-trial.json"),
        ):
            report = json.loads((RESULTS / name).read_bytes())
            current = module.sources()
            current[next(iter(current))] = "a" * 64
            with self.subTest(name=name), patch.object(module, "sources", return_value=current):
                with self.assertRaisesRegex(ValueError, "sources"):
                    module.joint(report)
                archived = module.joint(report, archived=True)
                report["sources"] = current
                self.assertEqual(module.joint(report), archived)
                with self.assertRaisesRegex(ValueError, "sources"):
                    module.joint(report, archived=True)

    def test_all_registrations_have_an_explicit_disposition(self):
        report = summary()
        self.assertEqual(sum(report["counts"].values()), report["total"])
        self.assertEqual(report["production_replacements"], 0)
        outside = report["service_routes_outside_replay"]
        self.assertIn("pp45/p8/default", outside)
        self.assertEqual(len(outside), 5)
        self.assertTrue(set(outside).isdisjoint(report["policies"]))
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

    def test_ddz_frozen_evidence_rejects_inconsistent_reports(self):
        cases = (
            ("short", lambda r: r["timing"]["candidate"]["samples_ns"].pop()),
            (
                "p99",
                lambda r: r["timing"]["candidate"].update(
                    p99_ns=10 * r["timing"]["original"]["p99_ns"]
                ),
            ),
            ("limits", lambda r: r.update(limits={})),
            ("model", lambda r: r.update(model_sha256="0" * 64)),
            ("games", lambda r: r.update(games=[])),
        )
        with TemporaryDirectory() as tmp:
            path = copytree(RESULTS, Path(tmp) / "results") / "ddz-v4.1-92001001.json"
            original = path.read_bytes()
            for case, change in cases:
                with self.subTest(case=case):
                    report = json.loads(original)
                    change(report)
                    path.write_text(json.dumps(report))
                    with self.assertRaisesRegex(ValueError, "ddz-v4.1-92001001"):
                        summary(path.parent)

    def test_ddz_semantics_are_checked_independently_of_file_digests(self):
        raw = (RESULTS / "ddz-v4-92003001.json").read_bytes()
        library = json.loads(raw)["library_sha256"]
        for change in (
            lambda r: r.pop("limits"),
            lambda r: r.update(files={}),
            lambda r: r.update(rules="bid123"),
            lambda r: r.update(paired=1),
            lambda r: r.update(model_calls=True),
            lambda r: r.update(raw_scores=1),
            lambda r: r.update(peak_rss_bytes=0),
            lambda r: r.update(peak_rss_bytes=512 * 1024**2 + 1),
            lambda r: r.update(elapsed_s=181),
            lambda r: r.update(elapsed_s=1e-9),
            lambda r: r.update(elapsed_s=float("nan")),
            lambda r: r["games"].pop(),
            lambda r: r["games"][1].update(candidate_net=99),
            lambda r: r["games"][0].update(trajectory="a" * 64),
            lambda r: r["paired_outcomes"].update(draw_deals=1),
            lambda r: r["timing"]["original"].update(samples_ns=[]),
            lambda r: r["timing"]["original"].update(p95_ns=1),
            lambda r: r["timing"]["candidate"].update(total_ns=1),
            lambda r: r["timing"]["candidate"]["samples_ns"].__setitem__(0, False),
        ):
            with self.subTest(line=change.__code__.co_firstlineno):
                report = json.loads(raw)
                change(report)
                with self.assertRaisesRegex(ValueError, "ddz-v4-92003001"):
                    evidence.ddz(report, "v4", 92003001, library)
        report = json.loads(raw)
        report.update(elapsed_s=181, verdict="hold")
        report["limits"]["wall"] = False
        evidence.ddz(report, "v4", 92003001, library)

    def test_matching_but_replaced_trajectories_and_false_resource_claims(self):
        with TemporaryDirectory() as tmp:
            folder = copytree(RESULTS, Path(tmp) / "results")
            path = folder / "value.json"
            original = path.read_bytes()
            for field, value in (("trajectory_sha256", "b" * 64), ("peak_rss_bytes", -1)):
                with self.subTest(field=field):
                    data = json.loads(original)
                    for side in ("original", "candidate"):
                        data["trials"][0][side][field] = value
                    path.write_text(json.dumps(data))
                    with self.assertRaisesRegex(ValueError, "phase2|value.json"):
                        summary(folder)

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
