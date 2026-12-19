#!/usr/bin/env bash
set -euo pipefail
ROOT="${BLT_ROOT:-/mnt/d/BLT-Thai}"
VENV="${BLT_VENV:-/root/.venvs/blt-thai}"
mkdir -p "$ROOT"/{cache,logs,runs,models,data} "$(dirname "$VENV")"
export PIP_CACHE_DIR="$ROOT/cache/pip"
export HF_HOME="$ROOT/cache/huggingface"
export HF_HUB_DISABLE_TELEMETRY=1
export PYTHONUNBUFFERED=1
if [[ ! -x "$VENV/bin/python" ]]; then
  python3 -m venv "$VENV"
fi
PY="$VENV/bin/python"
"$PY" -m pip install --upgrade 'pip<26' setuptools wheel
"$PY" -m pip install 'torch==2.6.0' --index-url https://download.pytorch.org/whl/cu124
"$PY" -m pip install -r "$(cd "$(dirname "$0")/.." && pwd)/requirements.txt"
"$PY" -m pip freeze > "$ROOT/logs/pip-freeze.txt"
"$PY" -c 'import torch,transformers,pythainlp; print("torch",torch.__version__,"cuda",torch.cuda.is_available(),"transformers",transformers.__version__,"pythainlp",pythainlp.__version__)'
