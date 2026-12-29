"""Independent GD108-v1 policy and explicit continuation handling."""
import json
import unittest
from unittest.mock import patch

from adapters import guandan
from deploy import artifacts
from engines.guandan import omni, policy
from projects.guandan.game import deal, next_deal


class OmniTests(unittest.TestCase):
    def test_weight_manifest(self):
        base = "engines/guandan/omni/"
        manifest = json.loads((artifacts.ROOT / base / "weights.json").read_bytes())
        self.assertEqual(len(manifest), 13)
        for name, digest in manifest.items():
            rel = base + "weights/" + name
            self.assertEqual(artifacts.group(rel), "guandan")
            self.assertEqual(artifacts.sha(artifacts.ROOT / rel), digest)

    def test_single_and_continuation(self):
        s = deal(732293000, 2)
        while s.turn is not None:
            i = guandan.choose(s, "omni")
            self.assertEqual(i, omni.choose(s.observe()))
            s = s.play(i)
        self.assertEqual(len(s.order), 4)
        new = next_deal(s, 732293001)
        view = new.observe()
        self.assertTrue(view.tribute or view.resisted)
        with self.assertRaises(ValueError):
            omni.choose(view)
        self.assertEqual(guandan.choose(new, "omni"), policy.choose(view, "standard"))

    @patch("adapters.guandan.which", return_value=None)
    def test_no_compiler(self, _):
        self.assertNotIn("omni", guandan.info()["profiles"])
