"""Task suites (benchmark/suites/*.json).

Suite membership is explicit and independent of directory discovery. Merely
placing a task in benchmark/ never adds it to a published evaluation suite.
"""
from __future__ import annotations

import json
from pathlib import Path, PurePosixPath
import re

from runner import config


SCHEMA_VERSION = 1
STATUS_NAMES = {"selected", "source_copy", "incomplete", "withdrawn", "candidate", "development"}


def _root(root: Path | None = None) -> Path:
    return Path(root or config.TEB_ROOT).resolve()


def _valid_key(key) -> bool:
    return (isinstance(key, str) and bool(key) and key != "." and
            PurePosixPath(key).as_posix() == key and not PurePosixPath(key).is_absolute() and
            ".." not in PurePosixPath(key).parts and "\\" not in key)


def load_suite(name: str, root: Path | None = None) -> list[dict]:
    """Return task records from a named suite, never infer membership by glob."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError(f"Invalid suite name: {name!r}")
    path = _root(root) / "benchmark/suites" / (name + ".json")
    if not path.is_file():
        raise ValueError(f"Unknown suite {name!r}; use `python -m runner list` to see available suites")
    data = json.loads(path.read_text())
    if not isinstance(data, dict) or data.get("schema_version") != SCHEMA_VERSION or data.get("name") != name:
        raise ValueError(f"Invalid suite header: {path}")
    tasks = data.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        raise ValueError(f"Suite {name!r} has no task records")
    keys, ids = set(), set()
    for task in tasks:
        if (not isinstance(task, dict) or not _valid_key(task.get("key")) or
                not isinstance(task.get("task_id"), str) or not task["task_id"] or
                not isinstance(task.get("group"), str) or not task["group"]):
            raise ValueError(f"Invalid task record in suite {name!r}: {task!r}")
        if task["key"] in keys or task["task_id"] in ids:
            raise ValueError(f"Duplicate task in suite {name!r}: {task['key']}")
        keys.add(task["key"])
        ids.add(task["task_id"])
    if data.get("expected_count", len(tasks)) != len(tasks):
        raise ValueError(f"Suite {name!r} count does not match expected_count")
    return tasks


def list_suites(root: Path | None = None) -> list[dict]:
    """Describe available suites without loading tasks or starting services."""
    out = []
    for path in sorted((_root(root) / "benchmark/suites").glob("*.json")):
        tasks = load_suite(path.stem, root)
        data = json.loads(path.read_text())
        out.append({"name": path.stem, "description": data.get("description", ""), "count": len(tasks)})
    return out
