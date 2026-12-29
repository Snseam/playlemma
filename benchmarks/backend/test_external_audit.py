"""Synthetic files only. No model, runtime, download or external cache is needed."""

import json
import os
import subprocess
import sys
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from benchmarks.backend import external_audit as audit
from benchmarks.backend import inventory


class ExternalAuditTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()

    def write(self, path, data):
        file = self.root / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(data)
        return file

    def test_empty_root_covers_exact_inventory_without_promoting_policies(self):
        result = audit.audit(self.root)
        rows = {r["id"]: r["external"] for r in inventory.inventory()["policies"] if r["external"]}
        self.assertEqual(len(rows), 38)
        self.assertEqual(result["policy_counts"], {"incomplete": 38})
        self.assertEqual(result["by_game"], {"guandan": 8, "pp45": 6, "doudizhu": 24})
        self.assertEqual(result["requirements"].keys(), inventory.EXTERNAL.keys())
        for name, group in result["requirements"].items():
            self.assertTrue(group["required"], name)
            self.assertEqual(set(group["issues"].values()), {"missing"})
        self.assertEqual(result["policies"].keys(), rows.keys())
        for key, row in result["policies"].items():
            self.assertEqual(set(row["external"]), set(rows[key]))
            self.assertEqual(row["backend"], "untested")
        self.assertEqual(result["runtime"], "not_checked")
        self.assertEqual(result["license"], "not_checked")
        self.assertEqual(result["file_counts"], {"missing": len(result["files"])})
        self.assertEqual(list(self.root.iterdir()), [])

    def test_refuse_traversal_links_at_every_level_and_special_files(self):
        regular = self.write("real/asset", b"sample")
        (self.root / "link").symlink_to(regular.parent, target_is_directory=True)
        (self.root / "file").symlink_to(regular)
        os.mkfifo(self.root / "fifo")
        for base, path in (
            (self.root, str(regular)),
            (self.root, "real/../real/asset"),
            (self.root, "link/asset"),
            (self.root / "link", "asset"),
            (self.root / "link" / "..", "real/asset"),
            (self.root, "file"),
            (self.root, "real"),
            (self.root, "fifo"),
        ):
            with self.subTest(path=path, root=base):
                self.assertEqual(
                    audit.inspect_file(base, path, {}), {"integrity": "unsafe", "pins": {}}
                )
        os.link(regular, self.root / "hardlink")
        self.assertEqual(audit.inspect_file(self.root, "hardlink", {})["integrity"], "unsafe")

    def test_reject_changed_unpinned_conflicting_and_invalid_evidence(self):
        file = self.write("sample", b"abc")
        digest = sha256(b"abc").hexdigest()

        def status(pins):
            return audit.inspect_file(self.root, "sample", pins)["integrity"]

        self.assertEqual(status({"lock": digest}), "verified")
        self.assertEqual(status({}), "unpinned")
        self.assertEqual(status({"lock": digest, "other": "0" * 64}), "conflicting_pins")
        self.assertEqual(status({"lock": None}), "invalid_pin")
        self.assertEqual(status({"lock": "short"}), "invalid_pin")
        file.write_bytes(b"changed")
        self.assertEqual(status({"lock": digest}), "mismatch")
        with patch.object(audit, "regular_file", side_effect=PermissionError):
            self.assertEqual(status({"lock": digest}), "unreadable")

    def test_static_literals_only_and_no_trust_in_cache_metadata(self):
        self.write("sample.py", b"raise RuntimeError()\nSHA = 'literal'\ndigest = fetch()\n")
        with patch.object(inventory, "ROOT", self.root):
            self.assertEqual(audit.lock("sample.py", "SHA"), {"SHA": "literal"})
            self.assertEqual(audit.lock("sample.py", "digest"), {})
        payload = b"raise RuntimeError('private bytes')"
        fake = sha256(payload).hexdigest()
        self.write(inventory.EXTERNAL["Kuapao"], f"digest = '{fake}'".encode())
        model = audit.PP + "challenge/cache/model.js"
        self.write(model, payload)
        self.write(audit.GD + "competition/mysolve.py", payload)
        self.write(
            audit.PP + "runfast_data/checkpoint.json", json.dumps({"weights_sha256": fake}).encode()
        )
        self.write(audit.PP + "runfast/cache/weights.bin", payload)
        result = audit.audit(self.root)
        self.assertEqual(result["files"][model]["integrity"], "mismatch")
        self.assertEqual(
            result["files"][audit.GD + "competition/mysolve.py"]["integrity"], "mismatch"
        )
        self.assertEqual(
            result["files"][audit.PP + "runfast/cache/weights.bin"]["integrity"], "unpinned"
        )
        self.assertEqual(result["policies"]["pp45/RunFast/default"]["status"], "incomplete")
        self.assertNotIn("private bytes", json.dumps(result))

    def test_archive_is_opaque_and_cannot_override_a_bad_loose_file(self):
        groups, pins = audit.declarations()
        payload = b"not a zip or checkpoint"
        digest = sha256(payload).hexdigest()
        for path in pins:
            if pins[path]:
                pins[path] = {"fixture": digest}
        self.write(audit.BUNDLE, payload)
        self.write(audit.DD + "hd-net.pt", payload)
        for role in audit.ROLES:
            self.write(audit.DD + f"pd-{role}.onnx", payload)
        with patch.object(audit, "declarations", return_value=(groups, pins)):
            rows = audit.audit(self.root)["policies"]
            self.assertEqual(rows["doudizhu/HyperDou/fixed"]["status"], "direct_match")
            self.assertEqual(rows["doudizhu/v8.6/bid123"]["status"], "archive_only")
            self.assertEqual(rows["doudizhu/PerfectDou/shared-actions"]["status"], "archive_only")
            self.write(audit.DD + "references/landlord_up_weights.ckpt", b"wrong")
            self.assertEqual(
                audit.audit(self.root)["policies"]["doudizhu/v8.6/bid123"]["status"], "incomplete"
            )
            for role in audit.ROLES:
                self.write(audit.DD + f"references/{role}_weights.ckpt", payload)
            (self.root / audit.BUNDLE).unlink()
            self.assertEqual(
                audit.audit(self.root)["policies"]["doudizhu/v8.6/bid123"]["status"], "direct_match"
            )

    def test_one_bad_role_blocks_only_its_consumers(self):
        groups, pins = audit.declarations()
        for group in ("DouZero WP", "DouZero ADP", "DouZero ResNet"):
            for path in groups[group]["required"]:
                self.write(path, b"role")
                pins[path] = {"fixture": sha256(b"role").hexdigest()}
        self.write(audit.DD + "ADP-landlord_down.ckpt", b"corrupt")
        with patch.object(audit, "declarations", return_value=(groups, pins)):
            rows = audit.audit(self.root)["policies"]
        self.assertEqual(rows["doudizhu/v5/ensemble"]["status"], "incomplete")
        self.assertEqual(rows["doudizhu/v6/rerank"]["status"], "direct_match")
        self.assertEqual(rows["doudizhu/DouZero/WP"]["status"], "direct_match")

    def test_cli_without_site_packages_paths_or_side_effects(self):
        self.write("benchmarks/backend/inventory.py", b"raise RuntimeError()")
        self.write(audit.GD + "lm/encoder.py", b"raise RuntimeError('cache payload')")
        before = set(self.root.rglob("*"))
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-S",
                "-m",
                "benchmarks.backend.external_audit",
                "--assets",
                str(self.root),
            ],
            cwd=inventory.ROOT,
            capture_output=True,
            check=True,
        )
        self.assertFalse(proc.stderr)
        self.assertNotIn(str(self.root).encode(), proc.stdout)
        self.assertNotIn(str(inventory.ROOT).encode(), proc.stdout)
        self.assertNotIn(b"cache payload", proc.stdout)
        self.assertEqual(json.loads(proc.stdout), audit.audit(self.root))
        self.assertEqual(set(self.root.rglob("*")), before)


if __name__ == "__main__":
    unittest.main()
