"""Atomic, data-only teaching snapshots shared across service accounts."""
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .store import encoded


def publish(path, value):
    """Replace the group-readable inference file without exposing any partial write."""
    payload = encoded(value) + b"\n"
    if path.exists() and path.read_bytes() == payload:
        return
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        try:
            f.write(payload)
            f.flush()
            os.fchmod(f.fileno(), 0o640)
            os.fsync(f.fileno())
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)
