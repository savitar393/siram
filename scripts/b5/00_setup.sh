#!/usr/bin/env bash
# Instal dependensi opsional B5 ke .venv utama, lalu cek environment.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

PY="${PY:-$ROOT/.venv/bin/python}"
if [[ ! -x "$PY" ]]; then
  echo "[ERROR] Python venv tidak ditemukan: $PY"
  echo "        Jalankan 'uv sync --frozen' atau set PY=/path/to/python."
  exit 1
fi

echo "=== Install dependensi B5 ==="
if command -v uv >/dev/null 2>&1; then
  uv pip install --python "$PY" -r requirements-b5.txt
else
  "$PY" -m pip install -r requirements-b5.txt
fi

echo
"$PY" scripts/b5/check_env.py
