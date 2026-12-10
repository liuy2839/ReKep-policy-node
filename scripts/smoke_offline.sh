#!/usr/bin/env bash
# 离线冒烟：配置自检 + 模板规划（不需要 MuJoCo / 模型权重）。
set -eu
REPO="$(cd "$(dirname "$0")/.." && pwd)"
PY="${CHECK_PYTHON:-python3}"
export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"

"$PY" -m rekep_policy info
"$PY" -m rekep_policy doctor
"$PY" -m rekep_policy plan \
  -i "pick the red cube and place it in the blue region" \
  --scene-objects "$REPO/examples/scene_objects.json"
echo "[ok] offline smoke"
