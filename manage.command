#!/bin/sh
set -eu
cd "$(dirname "$0")"
# The manager itself needs only the Python standard library.
if command -v uv >/dev/null 2>&1; then
    runner=$(uv python find --no-project --offline 3.12 2>/dev/null || true)
fi
exec "${runner:-python3}" -I -B manager/server.py "$@"
