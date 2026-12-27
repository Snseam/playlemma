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


if __name__ == "__main__":
    unittest.main()
