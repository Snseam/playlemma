"""Fetch and verify offloaded PlayLemma models and benchmark archives.

Supports ModelScope (魔搭), Hugging Face, and local staging directories using
only the Python 3.12 standard library. Supports individual model files and
deterministic .tar.gz benchmark bundles, verifying SHA-256 before writing.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import http.client
import json
import os
from pathlib import Path, PurePosixPath
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "manifests" / "assets.json"
MAX_BUNDLE_BYTES = 2 << 30  # 2 GiB safety cap
DEFAULT_REVISIONS = {"hf": "main", "modelscope": "master"}
DEFAULT_REPOS = {
    "models": "snseam/PlayLemma-Models",
    "benchmarks": "snseam/PlayLemma-Benchmarks",
}
RETRYABLE_HTTP_CODES = {408, 429, 500, 502, 503, 504}


class SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Strip credentials when following redirects to a different host."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None:
            old_host = (urllib.parse.urlsplit(req.full_url).hostname or "").lower()
            new_host = (urllib.parse.urlsplit(new_req.full_url).hostname or "").lower()
            if old_host != new_host:
                new_req.remove_header("Authorization")
                new_req.remove_header("Cookie")
        return new_req


def sha256_file(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def safe_dest(root: Path, rel: str) -> Path:
    posix = PurePosixPath(rel)
    if not posix.parts or posix.is_absolute() or ".." in posix.parts or "\\" in rel:
        raise ValueError(f"Unsafe relative path: {rel}")
    dest = (root / rel).resolve()
    if not dest.is_relative_to(root.resolve()):
        raise ValueError(f"Escaping path: {rel}")
    return dest


def load_manifest(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("format") != 2 or not isinstance(data.get("entries"), list):
        raise ValueError(f"Unsupported asset manifest format: {path}")
    return data


def select_entries(manifest: dict, groups: list[str]) -> list[dict]:
    if not groups or "all" in groups:
        return list(manifest["entries"])
    wanted = set(groups)
    known = {row["group"] for row in manifest["entries"]}
    unknown = sorted(wanted - known)
    if unknown:
        raise SystemExit(
            f"Unknown group(s): {', '.join(unknown)}. Available: {', '.join(sorted(known))}, all"
        )
    return [row for row in manifest["entries"] if row["group"] in wanted]


def resolve_revision(manifest: dict, mirror: str, override: str | None) -> str:
    if override:
        return override
    repos = manifest.get("repos", {})
    revisions = repos.get("revisions", {})
    if isinstance(revisions, dict) and revisions.get(mirror):
        return str(revisions[mirror])
    if mirror in DEFAULT_REVISIONS:
        return DEFAULT_REVISIONS[mirror]
    return str(repos.get("revision", "main"))


def resolve_token(mirror: str, explicit_token: str | None, anonymous: bool) -> str | None:
    if anonymous:
        return None
    if explicit_token:
        return explicit_token.strip() or None
    if mirror == "hf":
        env_tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        if env_tok and env_tok.strip():
            return env_tok.strip()
        hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
        tok_path = hf_home / "token"
        if tok_path.is_file():
            tok = tok_path.read_text(encoding="utf-8").strip()
            if tok:
                return tok
        return None
    if mirror == "modelscope":
        env_tok = os.environ.get("MODELSCOPE_API_TOKEN") or os.environ.get("MODELSCOPE_TOKEN")
        if env_tok and env_tok.strip():
            return env_tok.strip()
        return None
    return None


def remote_url(mirror: str, repo_type: str, repo_id: str, revision: str, remote_path: str) -> str:
    remote_path = remote_path.lstrip("/")
    if mirror == "hf":
        endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
        quoted_path = urllib.parse.quote(remote_path, safe="/")
        quoted_rev = urllib.parse.quote(revision, safe="")
        if repo_type == "dataset":
            return f"{endpoint}/datasets/{repo_id}/resolve/{quoted_rev}/{quoted_path}"
        return f"{endpoint}/{repo_id}/resolve/{quoted_rev}/{quoted_path}"
    if mirror == "modelscope":
        endpoint = os.environ.get("MODELSCOPE_ENDPOINT", "https://modelscope.cn").rstrip("/")
        segment = "datasets" if repo_type == "dataset" else "models"
        query = urllib.parse.urlencode({"Revision": revision, "FilePath": remote_path})
        return f"{endpoint}/api/v1/{segment}/{repo_id}/repo?{query}"
    raise ValueError(f"Unsupported mirror: {mirror}")


def cmd_list(manifest: dict, _args) -> int:
    stats = defaultdict(lambda: [0, 0, 0, set()])  # entries, unpacked_files, transfer_bytes, repos
    for row in manifest["entries"]:
        g = row["group"]
        stats[g][0] += 1
        stats[g][1] += row.get("file_count", 1)
        stats[g][2] += row["bytes"]
        stats[g][3].add(row["repo"])
    total_files = sum(v[1] for v in stats.values())
    total_bytes = sum(v[2] for v in stats.values())
    print(f"{'GROUP':22s} {'REPO':18s} {'FILES':>7s} {'TRANSFER':>11s}")
    for g in sorted(stats):
        _, files, sz, repos = stats[g]
        print(f"{g:22s} {','.join(sorted(repos)):18s} {files:7d} {sz/1048576:8.2f} MiB")
    print("-" * 62)
    print(f"{'all':22s} {'models+benchmarks':18s} {total_files:7d} {total_bytes/1048576:8.2f} MiB")
    return 0


def entry_hydrated(root: Path, row: dict) -> tuple[bool, str]:
    if row["kind"] == "file":
        dest = safe_dest(root, row["path"])
        if not dest.is_file():
            return False, "missing"
        if sha256_file(dest) != row["sha256"]:
            return False, "corrupted"
        return True, "ok"
    if row["kind"] == "tar.gz":
        for rel, expected in row.get("verify_files", {}).items():
            dest = safe_dest(root, rel)
            if not dest.is_file():
                return False, "missing"
            if sha256_file(dest) != expected:
                return False, "corrupted"
        return True, "ok"
    raise ValueError(f"Unknown entry kind: {row['kind']}")


def cmd_status(manifest: dict, args) -> int:
    root = args.root.resolve()
    entries = select_entries(manifest, args.group)
    ok = missing = corrupted = 0
    for row in entries:
        is_ok, state = entry_hydrated(root, row)
        if is_ok:
            ok += 1
        elif state == "missing":
            missing += 1
        else:
            corrupted += 1
            print(f"MISMATCH {row['remote_path']}", file=sys.stderr)
    print(f"Manifest entries: {len(entries)} | ok={ok} missing={missing} corrupted={corrupted}")
    return 0 if (missing == 0 and corrupted == 0) else 1


def download_to_temp(
    url: str,
    dest_dir: Path,
    expected_sha: str,
    token: str | None = None,
    retries: int = 3,
    timeout: int = 120,
) -> Path:
    opener = urllib.request.build_opener(SafeRedirectHandler)
    headers = {"User-Agent": "PlayLemma-AssetFetcher/2.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    last_err: Exception | None = None
    for attempt in range(1, max(1, retries) + 1):
        req = urllib.request.Request(url, headers=headers)
        with tempfile.NamedTemporaryFile(dir=dest_dir, delete=False) as tmp:
            tmp_path = Path(tmp.name)
            hasher = hashlib.sha256()
            total = 0
            try:
                with opener.open(req, timeout=timeout) as resp:
                    while chunk := resp.read(1 << 20):
                        total += len(chunk)
                        if total > MAX_BUNDLE_BYTES:
                            raise ValueError(f"Asset exceeds max size cap: {url}")
                        tmp.write(chunk)
                        hasher.update(chunk)
            except urllib.error.HTTPError as err:
                tmp_path.unlink(missing_ok=True)
                last_err = err
                if err.code in RETRYABLE_HTTP_CODES and attempt < retries:
                    time.sleep(min(2 ** (attempt - 1), 8))
                    continue
                raise
            except (urllib.error.URLError, TimeoutError, http.client.HTTPException, OSError) as err:
                tmp_path.unlink(missing_ok=True)
                last_err = err
                if attempt < retries:
                    time.sleep(min(2 ** (attempt - 1), 8))
                    continue
                raise
            except Exception:
                tmp_path.unlink(missing_ok=True)
                raise

        actual = hasher.hexdigest()
        if actual != expected_sha:
            tmp_path.unlink(missing_ok=True)
            raise ValueError(f"SHA-256 mismatch for {url}: got {actual}, expected {expected_sha}")
        return tmp_path

    assert last_err is not None
    raise last_err


def copy_local_to_temp(src: Path, dest_dir: Path, expected_sha: str) -> Path:
    if not src.is_file():
        raise FileNotFoundError(f"Missing local asset: {src}")
    with tempfile.NamedTemporaryFile(dir=dest_dir, delete=False) as tmp:
        tmp_path = Path(tmp.name)
        hasher = hashlib.sha256()
        try:
            with src.open("rb") as inp:
                while chunk := inp.read(1 << 20):
                    tmp.write(chunk)
                    hasher.update(chunk)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
    actual = hasher.hexdigest()
    if actual != expected_sha:
        tmp_path.unlink(missing_ok=True)
        raise ValueError(f"SHA-256 mismatch for {src}: got {actual}, expected {expected_sha}")
    return tmp_path


def extract_bundle_safely(bundle_path: Path, root: Path, expected_count: int) -> int:
    extracted = 0
    with tarfile.open(bundle_path, mode="r:gz") as tf:
        for member in tf:
            if member.isdir():
                continue
            if not member.isfile() or member.issparse():
                raise ValueError(f"Refusing non-regular archive member: {member.name}")
            dest = safe_dest(root, member.name)
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tf.extractfile(member) as src_fh, tempfile.NamedTemporaryFile(
                dir=dest.parent, delete=False
            ) as tmp:
                tmp_path = Path(tmp.name)
                try:
                    while chunk := src_fh.read(1 << 20):
                        tmp.write(chunk)
                except Exception:
                    tmp_path.unlink(missing_ok=True)
                    raise
            os.replace(tmp_path, dest)
            extracted += 1
    if extracted != expected_count:
        raise ValueError(f"Extracted {extracted} files, expected {expected_count}")
    return extracted


def cmd_fetch(manifest: dict, args) -> int:
    root = args.root.resolve()
    entries = select_entries(manifest, args.group)
    repos = manifest.get("repos", {})
    models_repo = args.models_repo or repos.get("models", {}).get(
        args.mirror, DEFAULT_REPOS["models"]
    )
    benchmarks_repo = args.benchmarks_repo or repos.get("benchmarks", {}).get(
        args.mirror, DEFAULT_REPOS["benchmarks"]
    )
    revision = resolve_revision(manifest, args.mirror, args.revision)
    token = resolve_token(args.mirror, args.token, args.anonymous)

    skipped = fetched = files_restored = 0
    with tempfile.TemporaryDirectory(prefix="playlemma-fetch-") as work_str:
        work = Path(work_str)
        for idx, row in enumerate(entries, 1):
            is_ok, _ = entry_hydrated(root, row)
            if is_ok and not args.force:
                skipped += 1
                continue

            repo_key = row["repo"]
            local_base = args.local_models if repo_key == "models" else args.local_benchmarks
            if local_base is not None:
                src = safe_dest(local_base.resolve(), row["remote_path"])
                tmp_path = copy_local_to_temp(src, work, row["sha256"])
            else:
                repo_id = models_repo if repo_key == "models" else benchmarks_repo
                repo_type = "model" if repo_key == "models" else "dataset"
                url = remote_url(args.mirror, repo_type, repo_id, revision, row["remote_path"])
                tmp_path = download_to_temp(
                    url,
                    work,
                    row["sha256"],
                    token=token,
                    retries=args.retries,
                )

            if row["kind"] == "file":
                dest = safe_dest(root, row["path"])
                dest.parent.mkdir(parents=True, exist_ok=True)
                os.replace(tmp_path, dest)
                files_restored += 1
            elif row["kind"] == "tar.gz":
                files_restored += extract_bundle_safely(tmp_path, root, row["file_count"])
                tmp_path.unlink(missing_ok=True)
                is_ok, state = entry_hydrated(root, row)
                if not is_ok:
                    raise ValueError(f"Post-extract verification failed ({state}) for {row['remote_path']}")
            else:
                raise ValueError(f"Unknown entry kind: {row['kind']}")

            fetched += 1
            if row["kind"] == "tar.gz" or fetched % 40 == 0 or idx == len(entries):
                print(
                    f"[{idx}/{len(entries)}] fetched={fetched} skipped={skipped} files_restored={files_restored}",
                    flush=True,
                )

    print(f"Done: entries={len(entries)} fetched={fetched} skipped={skipped} files_restored={files_restored}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--root", type=Path, default=ROOT)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="List available offloaded asset groups")

    p_status = sub.add_parser("status", help="Check local hydration status and SHA-256")
    p_status.add_argument("--group", action="append", default=[])

    p_fetch = sub.add_parser("fetch", help="Download or locally hydrate offloaded assets")
    p_fetch.add_argument("--group", action="append", default=[])
    p_fetch.add_argument("--mirror", choices=("modelscope", "hf"), default="modelscope")
    p_fetch.add_argument("--models-repo", help="Override model repo id")
    p_fetch.add_argument("--benchmarks-repo", help="Override dataset repo id")
    p_fetch.add_argument(
        "--revision",
        default=None,
        help="Override branch/tag/commit (defaults to master on modelscope, main on hf)",
    )
    p_fetch.add_argument("--token", default=None, help="Optional Bearer token for private mirrors")
    p_fetch.add_argument(
        "--anonymous",
        action="store_true",
        help="Disable automatic token lookup from env or local HF cache",
    )
    p_fetch.add_argument("--retries", type=int, default=3, help="Retry attempts per download")
    p_fetch.add_argument("--local-models", type=Path, help="Hydrate model files from a local directory")
    p_fetch.add_argument("--local-benchmarks", type=Path, help="Hydrate benchmark bundles from a local directory")
    p_fetch.add_argument("--force", action="store_true", help="Re-fetch even if files are already present")

    args = parser.parse_args(argv)
    manifest = load_manifest(args.manifest)
    return {"list": cmd_list, "status": cmd_status, "fetch": cmd_fetch}[args.command](manifest, args)


if __name__ == "__main__":
    raise SystemExit(main())
