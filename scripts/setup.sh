#!/usr/bin/env bash
# Creates .venv with the host dependencies and a .env from .env.example.
#   bash scripts/setup.sh            (TEB_SETUP_PYTHON=python3.12 selects the interpreter)
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python_cmd="${TEB_SETUP_PYTHON:-python3}"
"$python_cmd" -c 'import sys; sys.exit("Python 3.10 or newer is required") if sys.version_info < (3, 10) else None'
if [[ ! -d "$project_root/.venv" ]]; then
  "$python_cmd" -m venv "$project_root/.venv"
fi
if [[ ! -x "$project_root/.venv/bin/python" ]]; then
  echo "Existing .venv has no usable Python. Move it aside before retrying." >&2
  exit 1
fi
"$project_root/.venv/bin/python" -m pip install -r "$project_root/requirements-host.txt"
if [[ ! -e "$project_root/.env" ]]; then
  cp "$project_root/.env.example" "$project_root/.env"
fi
echo "Host environment ready: $project_root/.venv"
echo "Next: .venv/bin/python -m runner list --suite teb191"
echo "Check: .venv/bin/python -m runner doctor --offline"
