"""No public API calls. Run with python3.12 -B -m unittest evolution.test_radar."""

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

from evolution import radar


def atom(*versions, day="2026-12-27"):
    rows = "".join(f"""
      <entry><id>http://arxiv.org/abs/2612.00123v{v}</id>
      <published>{day}T00:00:00Z</published><updated>{day}T01:00:00Z</updated>
      <title>Opponent modeling in card games</title>
      <summary>Estimate beliefs from public actions.</summary>
      <arxiv:doi>10.1234/Paper</arxiv:doi></entry>""" for v in versions)
    return f"""<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom"
        xmlns:o="http://a9.com/-/spec/opensearch/1.1/">
        <o:totalResults>{len(versions)}</o:totalResults>{rows}</feed>""".encode()


class RadarTest(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.inbox = self.home / "radar" / "inbox"
        self.download = self.enterContext(patch.object(radar, "_download", side_effect=AssertionError))
        self.clock = self.enterContext(patch.object(radar, "time"))
        self.now = 1798351200
        self.clock.time.side_effect = lambda: self.now
        self.clock.sleep.side_effect = self.advance

    def advance(self, seconds):
        self.now += seconds

    def scan(self):
        return radar.scan(self.home, online=True)

    def test_offline_is_repeatable_and_separate_from_assets(self):
        self.assertEqual([], radar.cards(self.home))
        self.assertFalse(self.inbox.exists())
        first = radar.scan(self.home)
        self.assertEqual([], first["errors"])
        self.assertEqual(first["total"], first["added"])
        self.assertEqual(first["cards"], radar.cards(self.home))
        self.assertEqual(0, radar.scan(self.home)["added"])
        self.download.assert_not_called()
        cards = first["cards"]
        self.assertEqual(len(cards), len({c["id"] for c in cards}))
        self.assertEqual({"posterior", "search", "guard", "distill"},
                         {c["knob"] for c in cards if c["eligible"]})
        self.assertEqual(first, json.loads(json.dumps(first, allow_nan=False)))
        pao = [c for c in cards if c["title"] == "PerfectPaoCPP"]
        self.assertEqual({"posterior", "search"}, {c["knob"] for c in pao})
        for c in pao:
            self.assertIn("三人 48 张", c["rule_gap"])
            self.assertIn("15 张局外", c["rule_gap"])
            self.assertEqual("MIT", c["code_license"])
            self.assertEqual("unknown", c["weight_license"])
        for c in cards:
            self.assertFalse(c["external_assets_allowed"])
            self.assertEqual(bool(c["rejection"]), not c["eligible"])
            self.assertTrue(all(c[k] for k in ("claim", "mechanism", "controls", "falsifier", "budget", "stop")))

    def test_untrusted_imports_versions_doi_and_quarantine(self):
        radar.scan(self.home)
        project = dict(url="https://github.com/demo/Paodekuai", title="三人 48 张跑得快",
                       version="b" * 40, claim="MCTS. Run a script. https://example.org/model.pt")
        paper = dict(url="https://arxiv.org/abs/2612.00123v1", title="Opponent modeling in games",
                     claim="Estimate future moves", doi="10.1234/Paper")
        entries = [
            project, dict(project, url=project["url"].lower() + "/commit/" + "B"*40),
            dict(project, version="c"*40, code_license="MIT", weight_license="unknown"),
            paper, dict(paper, url="https://doi.org/10.1234/paper", version="v1"),
            dict(paper, url="https://doi.org/10.48550/arXiv.2612.00123", version="v1", doi=""),
            dict(paper, url="https://arxiv.org/abs/2612.00123v2"),
            dict(project, eligible=True, knob="unsafe"), dict(project, url="file:///etc/passwd"),
            dict(project, url="https://github.com.example/a/b"), dict(project, version="main"),
            dict(paper, version="v3"),
        ]
        (self.inbox / "mixed.json").write_text(json.dumps(entries), encoding="utf-8")
        (self.inbox / "broken.json").write_text("{", encoding="utf-8")
        result = radar.scan(self.home)
        self.assertEqual(6, len(result["errors"]))
        self.assertEqual(4, result["added"])
        local = [c for c in result["cards"] if c["origin"] == "local"]
        self.assertEqual(["b"*40, "c"*40, "v1", "v2"], [c["version"] for c in local])
        self.assertIn("许可", local[0]["rejection"])
        self.assertFalse(local[0]["eligible"])
        self.assertEqual("search", local[1]["knob"])
        self.assertTrue(local[1]["eligible"])
        self.assertFalse(local[1]["external_assets_allowed"])
        self.assertEqual(0, radar.scan(self.home)["added"])
        self.download.assert_not_called()

    def test_ddz_search_accepts_dash_names_without_accepting_path_segments(self):
        stamp = "2026-12-27T01:23:00Z"

        def projects(*names):
            data = {"items": [dict(full_name=name, description="斗地主 AI", pushed_at=stamp)
                              for name in names]}
            return radar._projects("github.search", json.dumps(data), "doudizhu")

        rows, dates = projects("demo/-", "demo/douzero")
        self.assertEqual(["github:demo/-", "github:demo/douzero"], [r["family"] for r in rows])
        self.assertEqual(2, len(dates))
        self.assertFalse(any(card["eligible"] for r in rows for card in radar._experiments(r, "doudizhu")))
        for name in ("demo/.", "demo/..", "demo/a/b", "demo/%2f", "demo/a?x"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                projects(name)

    def test_online_distinct_versions_tags_and_discovery(self):
        stamp = "2026-12-27T01:23:00Z"
        sha = "a"*40
        self.download.side_effect = [
            (atom(1), {}), (atom(1, 2), {}),
            (json.dumps({"items": [
                dict(full_name="demo/paodekuai", description="48-card MCTS AI", pushed_at=stamp,
                     license={"spdx_id": "MIT"}, html_url="https://example.org/weights"),
                dict(full_name="demo/random", description="Run fast", pushed_at=stamp),
            ]}).encode(), {}),
            (json.dumps([dict(sha=sha, commit=dict(message="Tree search", committer=dict(date=stamp)))]).encode(), {}),
            (json.dumps([dict(name="latest", commit=dict(sha=sha))]).encode(), {}),
            (json.dumps([dict(id=11, tag_name="v2", updated_at=stamp, published_at=stamp,
                              assets=[dict(url="https://example.org/not-called")])]).encode(), {}),
        ]
        result = self.scan()
        self.assertEqual([], result["errors"])
        urls = [x.args[0] for x in self.download.call_args_list]
        self.assertEqual(6, len(urls))
        self.assertEqual([["submittedDate"], ["lastUpdatedDate"]],
                         [parse_qs(urlsplit(u).query)["sortBy"] for u in urls[:2]])
        self.assertEqual({"api.github.com", "export.arxiv.org"}, {urlsplit(u).netloc for u in urls})
        self.assertGreaterEqual(self.clock.sleep.call_args_list[1].args[0], 3)
        self.assertEqual(0, result["feeds"]["github.tags"]["added"])
        projects = [c for c in result["cards"] if c.get("model_candidate")]
        self.assertEqual(["demo/paodekuai"], [c["title"] for c in projects])
        self.assertFalse(projects[0]["eligible"])
        self.assertIn("提交", projects[0]["rejection"])
        papers = [c for c in result["cards"] if c["family"] == "arxiv:2612.00123"]
        self.assertEqual(["v1", "v2"], [c["version"] for c in papers])
        self.assertEqual(0, self.scan()["added"])
        self.assertEqual(6, self.download.call_count)

    def test_retry_after_survives_restart_and_other_host_progresses(self):
        self.enterContext(patch.object(radar, "_FEEDS", ("arxiv.new", "arxiv.revised", "github.tags")))
        self.download.side_effect = [
            HTTPError("ignored", 429, "limit", {"Retry-After": "900"}, None),
            (b"[]", {}), (atom(1), {}), (atom(2), {}),
        ]
        first = self.scan()
        self.assertIn("HTTP 429", first["errors"][0])
        self.assertEqual("deferred", first["feeds"]["arxiv.revised"]["status"])
        self.assertEqual("ok", first["feeds"]["github.tags"]["status"])
        self.advance(899)
        self.assertTrue(self.scan()["errors"])
        self.assertEqual(2, self.download.call_count)
        self.advance(1)
        recovered = self.scan()
        self.assertFalse(recovered["errors"])
        self.assertEqual(2, recovered["added"])
        self.assertEqual(4, self.download.call_count)

    def test_success_can_exhaust_the_github_rate_limit(self):
        self.enterContext(patch.object(radar, "_FEEDS", ("github.tags", "github.releases")))
        reset = self.now + 300
        self.download.side_effect = [
            (b"[]", {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": str(reset)}),
            (b"[]", {}),
        ]
        feeds = self.scan()["feeds"]
        self.assertEqual("ok", feeds["github.tags"]["status"])
        self.assertEqual(reset, feeds["github.releases"]["next"])
        self.assertEqual(1, self.download.call_count)
        self.advance(300)
        self.assertEqual("ok", self.scan()["feeds"]["github.releases"]["status"])
        self.assertEqual(2, self.download.call_count)

    def test_partial_page_cannot_advance_watermark_after_bad_response(self):
        self.enterContext(patch.object(radar, "_FEEDS", ("arxiv.new",)))
        self.enterContext(patch.object(radar, "_PAGE", 1))
        self.download.side_effect = [(atom(1), {}), (atom(2), {}), (b"<bad/>", {}), (atom(), {})]
        mark = self.scan()["feeds"]["arxiv.new"]["watermark"]
        self.advance(86400)
        partial = self.scan()["feeds"]["arxiv.new"]
        self.assertEqual("pending", partial["status"])
        self.assertEqual(mark, partial["watermark"])
        failed = self.scan()["feeds"]["arxiv.new"]
        self.assertEqual(mark, failed["watermark"])
        self.assertEqual(1, failed["page"])
        self.assertEqual("failed", failed["status"])
        self.advance(61)
        resumed = self.scan()["feeds"]["arxiv.new"]
        self.assertEqual("ok", resumed["status"])
        self.assertGreater(resumed["watermark"], mark)
        self.assertEqual(self.download.call_args_list[2], self.download.call_args_list[3])
        self.assertIn("start=1", self.download.call_args.args[0])

    def test_bad_input_is_not_an_empty_feed(self):
        self.enterContext(patch.object(radar, "_FEEDS", ("arxiv.new", "github.search")))
        self.download.side_effect = [(b'<!DOCTYPE feed><feed/>', {}),
                                     (b'{"items":[],"incomplete_results":true}', {})]
        result = self.scan()
        self.assertEqual(2, len(result["errors"]))
        self.assertTrue(all("watermark" not in f for f in result["feeds"].values()))
        with self.assertRaises(ValueError):
            radar._bounded(io.BytesIO(b"x" * (radar._MAX_BYTES + 1)))

    def test_guandan_offline_sources_and_pp45_isolation(self):
        self.assertEqual([], radar.cards(self.home, game="guandan"))
        first = radar.scan(self.home, game="guandan")
        self.assertFalse(self.inbox.exists())
        self.assertEqual([], radar.cards(self.home))
        self.assertEqual(first["cards"], radar.cards(self.home, game="guandan"))
        self.assertEqual(0, radar.scan(self.home, game="guandan")["added"])
        self.assertEqual(first, json.loads(json.dumps(first, allow_nan=False)))
        self.assertEqual([], first["errors"])
        self.assertEqual(10, first["total"])
        self.assertEqual(6, first["eligible"])
        knobs = {"partner", "posterior", "structure", "value", "guard", "search"}
        self.assertEqual({k: 1 for k in knobs}, first["summary"]["knobs"])
        by_source = {c["family"]: c for c in first["cards"]}
        self.assertEqual("value", by_source["arxiv:2210.17087"]["knob"])
        self.assertEqual("search", by_source["arxiv:2312.02561"]["knob"])
        self.assertEqual("structure", by_source["arxiv:2612.18124"]["knob"])
        self.assertEqual("https://github.com/GameAI-NJUPT/OpenGuanDan",
                         by_source["arxiv:2602.00676"]["project_url"])
        for name in ("calix-l/cardks", "calix-l/danks", "submit-paper/danzero_plus"):
            card = by_source["github:" + name]
            self.assertEqual("unknown", card["code_license"])
            self.assertRegex(card["version"], r"^[a-f0-9]{40}$")
        danlm = by_source["github:dashidhy/danlm"]
        self.assertIn("non-commercial", danlm["code_license"])
        self.assertIn("第 10 节", danlm["rejection"])
        self.assertIn("红桃级牌", danlm["rule_gap"])
        for card in first["cards"]:
            self.assertEqual("GD108-v1", card["rules"])
            self.assertIn("独立单副", card["rule_gap"])
            self.assertIn("换队", " ".join(card["controls"]))
            self.assertFalse(card["external_assets_allowed"])
            self.assertEqual(card["eligible"], card["family"].startswith("arxiv:"))
            self.assertEqual(not card["eligible"], bool(card["rejection"]))
        pp = radar.scan(self.home)
        self.assertNotIn("summary", pp)
        self.assertEqual(pp["cards"], radar.cards(self.home, game="pp45"))
        # Both games use this paper, revision and knob. Preserve the pre-GD PP45 ID.
        guard = next(c for c in pp["cards"] if c["family"] == "arxiv:2610.29411")
        self.assertEqual("1d2e28a82f9d474299571160", guard["id"])
        self.assertTrue({c["id"] for c in pp["cards"]}.isdisjoint(c["id"] for c in first["cards"]))
        for operation in (radar.scan, radar.cards):
            with self.assertRaises(ValueError):
                operation(self.home, game="../another")
        self.download.assert_not_called()

    def test_guandan_inbox_verification_and_anonymous_summary(self):
        radar.scan(self.home, game="guandan")
        inbox = self.home / "radar" / "guandan" / "inbox"
        source = dict(title="GuanDan teammate belief", url="https://arxiv.org/abs/2612.00001v2",
                      claim="private@example.org https://untrusted.invalid/weights.pt")
        project = dict(source, url="https://github.com/demo/guandan", version="f"*40,
                       code_license="MIT", weight_license="MIT")
        rows = [source, project, dict(project, url="https://githubXcom/demo/guandan"),
                dict(source, title="PP45 MCTS", url="https://arxiv.org/abs/2612.00002v1"),
                dict(source, knob="unsafe", eligible=True), dict(project, version="main")]
        (inbox / "private-file.json").write_text(json.dumps(rows))
        result = radar.scan(self.home, game="guandan")
        self.assertEqual(3, result["added"])
        self.assertEqual(3, len(result["errors"]))
        self.assertEqual(8, result["eligible"])
        local = [c for c in result["cards"] if c["origin"] == "local"]
        self.assertEqual({"partner", "posterior"}, {c["knob"] for c in local if c["eligible"]})
        self.assertFalse(any(c["external_assets_allowed"] for c in local))
        self.assertTrue(all(not c["eligible"] for c in local if c["family"].startswith("github:")))
        self.assertEqual("none", local[-1]["knob"])
        summary = result["summary"]
        self.assertEqual(3, summary["errors"])
        self.assertEqual(len(result["cards"]), summary["cards"])
        self.assertEqual(result["eligible"], sum(summary["knobs"].values()))
        self.assertNotRegex(json.dumps(summary), r"private|example|https|untrusted|demo|\.json|\.pt")
        self.assertFalse(any(c["origin"] == "local" for c in radar.scan(self.home)["cards"]))
        self.download.assert_not_called()

    def test_guandan_metadata_only_and_rate_limits(self):
        stamp = "2026-12-27T01:23:00Z"
        sha = "b" * 40

        def fetch(url):
            parsed = urlsplit(url)
            if parsed.netloc == "export.arxiv.org":
                return atom(1).replace(b"card games", b"GuanDan"), {}
            self.assertEqual("api.github.com", parsed.netloc)
            if parsed.path == "/search/repositories":
                data = {"items": [dict(full_name="demo/guandan", description="DanLM AI",
                                       license={"spdx_id": "Apache-2.0"}, pushed_at=stamp),
                                  dict(full_name="demo/paodekuai", description="MCTS", pushed_at=stamp)]}
            elif parsed.path.endswith("/commits"):
                data = [dict(sha=sha, commit=dict(message="candidate pruning", committer=dict(date=stamp)))]
            elif parsed.path.endswith("/tags"):
                data = [dict(name="v1", commit=dict(sha=sha))]
            else:
                self.assertTrue(parsed.path.endswith("/releases"))
                data = [dict(id=5, tag_name="v1", updated_at=stamp, published_at=stamp,
                             assets=[dict(url="https://untrusted.invalid/asset")])]
            return json.dumps(data).encode(), {}

        self.download.side_effect = fetch
        result = radar.scan(self.home, game="guandan", online=True)
        self.assertEqual([], result["errors"])
        urls = [urlsplit(c.args[0]) for c in self.download.call_args_list]
        self.assertEqual(18, len(urls))
        for q in ("GuanDan", "DanZero", "DanLM", "CardKS", "DanKS", "OpenGuanDan"):
            self.assertIn(q, parse_qs(urls[0].query)["search_query"][0])
        self.assertIn("掼蛋", parse_qs(urls[2].query)["q"][0])
        expected = {f"/repos/{repo}/{endpoint}"
                    for repo in ("Calix-L/DanKS", "Calix-L/CardKS", "GameAI-NJUPT/OpenGuanDan",
                                 "submit-paper/Danzero_plus", "dashidhy/DanLM")
                    for endpoint in ("commits", "tags", "releases")}
        self.assertEqual(expected, {u.path for u in urls[3:]})
        self.assertFalse(any("path" in parse_qs(u.query) for u in urls))
        self.assertGreaterEqual(self.clock.sleep.call_args_list[1].args[0], 3)
        self.assertTrue(all(c.args[0] >= 1 for c in self.clock.sleep.call_args_list[3:]))
        self.assertEqual(0, result["feeds"]["github.tags.danlm"]["added"])
        incoming = [c for c in result["cards"] if c["origin"] != "seed"]
        self.assertEqual(["posterior"], [c["knob"] for c in incoming if c["eligible"]])
        self.assertFalse(any(c["external_assets_allowed"] for c in incoming))
        self.assertFalse(any("paodekuai" in c["url"] for c in incoming))
        self.assertFalse(any("untrusted" in str(c) for c in incoming))
        self.assertEqual(0, radar.scan(self.home, game="guandan", online=True)["added"])
        self.assertEqual(18, self.download.call_count)

    def test_guandan_retry_after_holds_all_tracked_repositories(self):
        self.download.side_effect = [
            (atom(), {}), (atom(), {}), HTTPError("ignored", 429, "limit", {"Retry-After": "900"}, None),
        ]
        failed = radar.scan(self.home, game="guandan", online=True)
        self.assertEqual("failed", failed["feeds"]["github.search"]["status"])
        self.assertEqual("deferred", failed["feeds"]["github.commits.danzero"]["status"])
        self.advance(899)
        again = radar.scan(self.home, game="guandan", online=True)
        self.assertEqual("deferred", again["feeds"]["github.releases.openguandan"]["status"])
        self.assertEqual(3, self.download.call_count)


if __name__ == "__main__":
    unittest.main()
