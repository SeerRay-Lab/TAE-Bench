"""Append-only JSONL logs of tool calls: one global log plus one step log per benchmark run."""

import contextvars
import json
import threading
from pathlib import Path

from teb_tools.core import config

run_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("teb_run_id", default="-")
channel_var: contextvars.ContextVar[str] = contextvars.ContextVar("teb_channel", default="-")

_lock = threading.Lock()
MAX_LOGGED_OUTPUT_CHARS = 200_000


def run_log_dir(run_id: str) -> Path:
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in run_id) or "_"
    return Path(config.LOG_DIR) / "runs" / safe


def log_step(record: dict) -> None:
    """Write one step record to logs/tool_calls.jsonl and logs/runs/<run_id>/steps.jsonl."""
    line = json.dumps(record, ensure_ascii=False, default=str) + "\n"
    per_run = run_log_dir(record.get("run_id", "-")) / "steps.jsonl"
    with _lock:
        for path in (Path(config.LOG_DIR) / "tool_calls.jsonl", per_run):
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as fh:
                fh.write(line)
