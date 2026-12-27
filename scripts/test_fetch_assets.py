"""Unit tests for scripts/fetch_assets.py (stdlib only)."""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
import urllib.request

from scripts import fetch_assets as fa


class FetchAssetsTests(unittest.TestCase):
    def test_remote_url_and_default_revisions(self) -> None:
        manifest = {
            "format": 2,
            "repos": {
                "revision": "main",
                "revisions": {"hf": "main", "modelscope": "master"},
                "models": {
                    "hf": "snseam/PlayLemma-Models",
                    "modelscope": "snseam/PlayLemma-Models",
                },
                "benchmarks": {
                    "hf": "snseam/PlayLemma-Benchmarks",
                    "modelscope": "snseam/PlayLemma-Benchmarks",
                },
            },
            "entries": [],
        }
        self.assertEqual(fa.resolve_revision(manifest, "hf", None), "main")
        self.assertEqual(fa.resolve_revision(manifest, "modelscope", None), "master")
        self.assertEqual(fa.resolve_revision(manifest, "modelscope", "v1.0"), "v1.0")

        self.assertEqual(
            fa.remote_url("hf", "model", "snseam/PlayLemma-Models", "main", "a/b.bin"),
            "https://huggingface.co/snseam/PlayLemma-Models/resolve/main/a/b.bin",
        )
        self.assertEqual(
            fa.remote_url("hf", "dataset", "snseam/PlayLemma-Benchmarks", "main", "bundles/x.tar.gz"),
            "https://huggingface.co/datasets/snseam/PlayLemma-Benchmarks/resolve/main/bundles/x.tar.gz",
        )
        self.assertEqual(
            fa.remote_url("modelscope", "model", "snseam/PlayLemma-Models", "master", "a/b.bin"),
            "https://modelscope.cn/api/v1/models/snseam/PlayLemma-Models/repo?Revision=master&FilePath=a%2Fb.bin",
        )
        self.assertEqual(
            fa.remote_url(
                "modelscope", "dataset", "snseam/PlayLemma-Benchmarks", "master", "bundles/x.tar.gz"
            ),
            "https://modelscope.cn/api/v1/datasets/snseam/PlayLemma-Benchmarks/repo?Revision=master&FilePath=bundles%2Fx.tar.gz",
        )

    def test_safe_redirect_strips_auth_cross_host_only(self) -> None:
        handler = fa.SafeRedirectHandler()
        orig = urllib.request.Request(
            "https://modelscope.cn/api/v1/models/snseam/PlayLemma-Models/repo?Revision=master&FilePath=x",
            headers={"Authorization": "Bearer secret", "Cookie": "a=b"},
        )
        same_host = handler.redirect_request(
            orig, None, 302, "Found", {}, "https://modelscope.cn/other"
        )
        self.assertIsNotNone(same_host)
        self.assertEqual(same_host.get_header("Authorization"), "Bearer secret")

        other_host = handler.redirect_request(
            orig, None, 302, "Found", {}, "https://oss.example.com/signed-object"
        )
        self.assertIsNotNone(other_host)
        self.assertIsNone(other_host.get_header("Authorization"))
        self.assertIsNone(other_host.get_header("Cookie"))

    def test_safe_dest_rejects_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self.assertEqual(fa.safe_dest(root, "a/b.txt"), (root / "a/b.txt").resolve())
            for bad in ("../escape", "/abs/path", "a/../../escape", "a\\b", ""):
                with self.assertRaises(ValueError):
                    fa.safe_dest(root, bad)

    def test_local_roundtrip_file_and_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            models = base / "models"
            benches = base / "benches"
            target = base / "target"
            models.mkdir()
            benches.mkdir()
            target.mkdir()

            m_rel = "projects/pp45/v14_data/learn/m.bin"
            m_src = models / m_rel
            m_src.parent.mkdir(parents=True)
            m_src.write_bytes(b"model-bytes")
            m_sha = hashlib.sha256(b"model-bytes").hexdigest()

            b_payload = b'{"ok":true}\n'
            b_rel = "benchmarks/demo/out.jsonl"
            b_sha_inner = hashlib.sha256(b_payload).hexdigest()
            bundle = benches / "bundles" / "demo.tar.gz"
            bundle.parent.mkdir(parents=True)
            inner_src = base / "inner.jsonl"
            inner_src.write_bytes(b_payload)
            with bundle.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
                with tarfile.open(mode="w|", fileobj=gz) as tf:
                    info = tarfile.TarInfo(name=b_rel)
                    info.size = len(b_payload)
                    info.mtime = 0
                    with inner_src.open("rb") as fh:
                        tf.addfile(info, fh)
            bundle_sha = fa.sha256_file(bundle)

            manifest_path = base / "assets.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "format": 2,
                        "repos": {
                            "revisions": {"hf": "main", "modelscope": "master"},
                            "models": {"hf": "snseam/PlayLemma-Models", "modelscope": "snseam/PlayLemma-Models"},
                            "benchmarks": {
                                "hf": "snseam/PlayLemma-Benchmarks",
                                "modelscope": "snseam/PlayLemma-Benchmarks",
                            },
                        },
                        "entries": [
                            {
                                "kind": "file",
                                "path": m_rel,
                                "remote_path": m_rel,
                                "repo": "models",
                                "group": "demo-models",
                                "bytes": 11,
                                "file_count": 1,
                                "sha256": m_sha,
                            },
                            {
                                "kind": "tar.gz",
                                "remote_path": "bundles/demo.tar.gz",
                                "repo": "benchmarks",
                                "group": "demo-bench",
                                "bytes": bundle.stat().st_size,
                                "unpacked_bytes": len(b_payload),
                                "file_count": 1,
                                "sha256": bundle_sha,
                                "verify_files": {b_rel: b_sha_inner},
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )

            self.assertEqual(
                fa.main(["--manifest", str(manifest_path), "--root", str(target), "status"]), 1
            )
            self.assertEqual(
                fa.main(
                    [
                        "--manifest",
                        str(manifest_path),
                        "--root",
                        str(target),
                        "fetch",
                        "--local-models",
                        str(models),
                        "--local-benchmarks",
                        str(benches),
                        "--group",
                        "all",
                    ]
                ),
                0,
            )
            self.assertEqual(
                fa.main(["--manifest", str(manifest_path), "--root", str(target), "status"]), 0
            )
            self.assertEqual((target / m_rel).read_bytes(), b"model-bytes")
            self.assertEqual((target / b_rel).read_bytes(), b_payload)


if __name__ == "__main__":
    unittest.main()
