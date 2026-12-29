#!/usr/bin/env bash
# Launcher: prefer the repo venv's arena-bridge, fall back to PATH.
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -x "$DIR/.venv/bin/arena-bridge" ]; then
  exec "$DIR/.venv/bin/arena-bridge" "$@"
fi
exec arena-bridge "$@"
