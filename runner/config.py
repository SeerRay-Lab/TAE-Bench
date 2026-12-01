"""Paths and endpoints of a TAE-Bench installation. Everything is overridable through environment variables."""

import os
from pathlib import Path

TEB_ROOT = Path(os.environ.get("TEB_ROOT", Path(__file__).resolve().parents[1]))


def _load_dotenv(path: Path) -> None:
    """Load KEY=VALUE lines from the repo .env into the process env, without overriding anything
    already set. Lets `python3 -m runner ...` pick up TEB_MODEL_* etc. with no `set -a; . ./.env`."""
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if key:
            os.environ.setdefault(key, value.strip().strip('"').strip("'"))


_load_dotenv(TEB_ROOT / ".env")
# Each task is a self-contained directory benchmark/<task_id>/ with task.yaml, materials/ and gold/.
TASKS_DIR = Path(os.environ.get("TEB_TASKS_DIR", TEB_ROOT / "benchmark"))
RESULTS_DIR = Path(os.environ.get("TEB_RESULTS_DIR", TEB_ROOT / "results"))
# Host directory mounted as /workspace in teb-tools; run roots are created under its runs/ subdirectory.
SERVER_WORKSPACE = Path(os.environ.get("TEB_SERVER_WORKSPACE", TEB_ROOT / "workspace"))
SERVER_LOGS = Path(os.environ.get("TEB_SERVER_LOGS", TEB_ROOT / "logs"))

TOOLS_URL = os.environ.get("TEB_TOOLS_URL", "http://127.0.0.1:8765")

TASK_IMAGE = os.environ.get("TEB_TASK_IMAGE", "teb-task:0.3")
TASK_NETWORK = os.environ.get("TEB_TASK_NETWORK", "teb-exec")            # internal: teb-tools <-> task containers
TASK_EGRESS_NETWORK = os.environ.get("TEB_TASK_EGRESS_NETWORK", "teb-egress")  # internet; "" = no internet
TASK_CPUS = os.environ.get("TEB_TASK_CPUS", "2")
TASK_MEMORY = os.environ.get("TEB_TASK_MEMORY", "4g")
TASK_PIDS = os.environ.get("TEB_TASK_PIDS", "256")
