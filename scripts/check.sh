#!/usr/bin/env bash
# 纯逻辑自检：不建仿真、不连 dora / benchmark。
set -u
REPO="$(cd "$(dirname "$0")/.." && pwd)"
PY="${CHECK_PYTHON:-python3}"
if "$PY" -m pytest -q -p no:cacheprovider "$REPO/tests"; then
  echo "[ok] tests passed"
  exit 0
fi
echo "[fail] tests failed"
exit 1
