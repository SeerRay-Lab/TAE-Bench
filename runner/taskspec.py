"""Task package format. This is the only module that knows how a task is laid out on disk.

    benchmark/<task_id>/task.yaml      metadata, prompt, answer_schema, budget   (visible to the model: prompt only)
    benchmark/<task_id>/materials/     files copied into the run workspace; git keeps no empty directories, so an
                                       empty directory the workspace must contain holds a `.teb-empty-dir` file,
                                       which the checkpoint build removes (the model sees the empty directory)
    benchmark/<task_id>/gold/          never mounted anywhere
        checker.py                optional: def check(ctx) -> dict; default = field comparison of answer.json
        answer.json               {"fields": {name: {"value", "compare", ..., "weight", "required"}}}
        checkpoints.yaml          optional intermediate results
        gold_calls.yaml           reference path as tool calls (executed by `python3 utils/gold.py`)
        gold_path.jsonl           recorded execution of gold_calls.yaml

Change this module (and the evaluate/ helpers) when the annotation spec changes; runner, harness and trajectory
analysis only use the Task object below.
"""

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from runner import config

# Placeholder that lets git carry an empty materials directory (e.g. an outbox/ the solver writes into, or the
# refs/heads/ of a bare git repository); removed before the files enter the task container.
EMPTY_DIR_MARKER = ".teb-empty-dir"


@dataclass
class Task:
    task_id: str
    version: int
    prompt: str
    materials_dir: Path
    gold_dir: Path
    answer_schema: dict                       # field -> {"type": ...}; sent to the server for submit_answer
    max_steps: int | None = None
    max_minutes: float = 60.0
    meta: dict = field(default_factory=dict)  # everything else from task.yaml (domain, modalities, ...)

    @property
    def checker_path(self) -> Path:
        return self.gold_dir / "checker.py"

    @property
    def gold_answer_path(self) -> Path:
        return self.gold_dir / "answer.json"

    @property
    def checkpoints_path(self) -> Path:
        return self.gold_dir / "checkpoints.yaml"

    @property
    def gold_calls_path(self) -> Path:
        return self.gold_dir / "gold_calls.yaml"

    @property
    def gold_path_log(self) -> Path:
        return self.gold_dir / "gold_path.jsonl"

    def gold_answer(self) -> dict:
        return json.loads(self.gold_answer_path.read_text()) if self.gold_answer_path.exists() else {"fields": {}}

    def checkpoints(self) -> list[dict]:
        if not self.checkpoints_path.exists():
            return []
        return yaml.safe_load(self.checkpoints_path.read_text()) or []

    def gold_calls(self) -> list[dict]:
        return yaml.safe_load(self.gold_calls_path.read_text()) or []

    def gold_steps(self) -> dict:
        """Reference step counts from the recorded gold path: all counted steps and must-only steps."""
        summary = self.gold_dir / "gold_summary.json"
        return json.loads(summary.read_text()) if summary.exists() else {}


# Working copies (e.g. benchmark/tmp/, graph rewrites) are not part of the task tree: bare IDs and `--task all`
# ignore them; run one with its explicit path (`tmp/<source>/<task>`) or point TEB_TASKS_DIR at it.
SCRATCH_DIRS = {"tmp"}


def task_yamls(root: Path) -> list[Path]:
    """Tasks live at <root>/<task>/ or <root>/<source>/<task>/; a full rglob would walk every materials tree."""
    root = Path(root).resolve()
    found = [*root.glob("*/task.yaml"), *root.glob("*/*/task.yaml")]
    return sorted(p for p in found if not SCRATCH_DIRS & set(p.relative_to(root).parts[:-1]))


def resolve_task_dir(task_id: str, tasks_dir: Path | None = None) -> Path:
    """Resolve a canonical benchmark key, explicit path, or unique legacy ID.

    Canonical keys such as ``final/real_ami_cost_replay`` are independent of
    TEB_TASKS_DIR. An explicitly supplied tasks_dir takes priority for custom
    task trees. Every successful result is absolute, including callers that
    supply ``Path('benchmark/final')``.
    """
    task_id = str(task_id)
    root = Path(tasks_dir or config.TASKS_DIR).resolve()
    benchmark = (Path(config.TEB_ROOT) / "benchmark").resolve()
    requested = Path(task_id)
    if requested.name == task_id:
        matches = [p.parent for p in task_yamls(root) if p.parent.name == task_id]
        if len(matches) > 1:
            raise ValueError(f"ambiguous task ID {task_id!r}; use a source/task path: {matches}")
        if len(matches) == 1:
            return matches[0]
    candidates: list[Path] = []
    if requested.is_absolute():
        candidates.append(requested)
    else:
        parts = requested.parts
        canonical = Path(*parts[1:]) if parts and parts[0] == "benchmark" else requested
        if tasks_dir is not None:
            candidates.append(root / requested)
        if len(parts) > 1:
            candidates.extend([benchmark / canonical, root / requested])
        else:
            candidates.append(root / requested)
            if tasks_dir is None:
                # Root-level suite keys (e.g. shell_env_v1) are also valid
                # canonical keys when TEB_TASKS_DIR scopes legacy-ID lookup.
                candidates.append(benchmark / requested)
    for direct in candidates:
        if (direct / "task.yaml").is_file():
            return direct.resolve()
    raise FileNotFoundError(f"task.yaml not found for {task_id!r} under {root}")


def load_task(task_id: str, tasks_dir: Path | None = None, gold_dir: Path | None = None) -> Task:
    task_dir = resolve_task_dir(task_id, tasks_dir)
    gold_dir = Path(gold_dir).resolve() if gold_dir is not None else task_dir / "gold"
    spec = yaml.safe_load((task_dir / "task.yaml").read_text())
    budget = spec.get("budget") or {}
    known = {"task_id", "version", "prompt", "answer_schema", "budget"}
    return Task(
        task_id=spec.get("task_id", task_dir.name),
        version=int(spec.get("version", 1)),
        prompt=spec["prompt"].strip(),
        materials_dir=task_dir / "materials",
        gold_dir=gold_dir,
        answer_schema=spec.get("answer_schema") or {},
        max_steps=budget.get("max_steps"),
        max_minutes=float(budget.get("max_minutes", 60)),
        meta={k: v for k, v in spec.items() if k not in known},
    )


def _file_hash(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def _rules_hash(directory: Path) -> str:
    """Hash rule sources and data, excluding interpreter-generated bytecode."""
    digest = hashlib.sha256()
    for path in sorted(directory.rglob("*")) if directory.is_dir() else []:
        if not path.is_file() or "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        digest.update(path.relative_to(directory).as_posix().encode())
        digest.update(b"\0")
        digest.update(bytes.fromhex(_file_hash(path)))
    return digest.hexdigest()


def _gold_support_hash(directory: Path) -> str:
    """Hash helper code and auxiliary judging data, but not execution receipts.

    Checkers may import gold-level helpers or read reference/upstream trees.
    Those files must be pinned along with checker.py. rules/ and the primary
    grading files have their own hashes; recorded reference executions do not
    affect the grading implementation.
    """
    excluded = {"rules", "answer.json", "checker.py", "evidence.yaml",
                "gold_calls.yaml", "gold_path.jsonl", "gold_summary.json", "__pycache__"}
    files = []
    if directory.is_dir():
        for child in directory.iterdir():
            if child.name in excluded:
                continue
            files.extend(child.rglob("*") if child.is_dir() else [child])
    digest = hashlib.sha256()
    for path in sorted(files):
        if not path.is_file() or "__pycache__" in path.parts or path.suffix in {".pyc", ".pyo"}:
            continue
        digest.update(path.relative_to(directory).as_posix().encode())
        digest.update(b"\0")
        digest.update(bytes.fromhex(_file_hash(path)))
    return digest.hexdigest()


def task_identity(task: Task) -> dict:
    """Portable task identity for a run, independent of the selection directory.

    The key identifies the exact package, not just its legacy task_id. Hashes
    lock the prompt/specification and grading sources; material contents are
    covered separately by the execution environment's checkpoint digest.
    """
    repository = Path(config.TEB_ROOT).resolve()
    benchmark = repository / "benchmark"
    task_dir = task.materials_dir.parent.resolve()
    key = task_dir.relative_to(benchmark).as_posix() if task_dir.is_relative_to(benchmark) else str(task_dir)
    identity = {
        "identity_version": 1,
        "task_key": key,
        "task_path": key,
        "task_version": task.version,
        "task_hashes": {
            "task_yaml": _file_hash(task_dir / "task.yaml"),
            "answer": _file_hash(task.gold_answer_path),
            "checker": _file_hash(task.checker_path),
            "evidence": _file_hash(task.gold_dir / "evidence.yaml"),
            "rules": _rules_hash(task.gold_dir / "rules"),
            "gold_support": _gold_support_hash(task.gold_dir),
        },
    }
    if task.gold_dir.resolve() != task_dir / "gold":
        gold = task.gold_dir.resolve()
        identity["gold_path"] = gold.relative_to(repository).as_posix() if gold.is_relative_to(repository) else str(gold)
    return identity


def load_archived_task(meta: dict, allow_changed: bool = False) -> Task:
    """Load the exact archived task, rejecting changed grading sources by default.

    Legacy records without hashes still load, but do not acquire a claim that
    their original task or checker version has been verified. A missing old
    absolute path under ``.../benchmark/`` can relocate to the current clone.
    """
    key = meta.get("task_key") or meta.get("task_path") or meta.get("task_id")
    if not isinstance(key, str) or not key.strip():
        raise ValueError("Run metadata does not identify a task")
    key = key.strip()
    repository = Path(config.TEB_ROOT).resolve()
    requested = Path(key)
    if not requested.is_absolute() and ".." in requested.parts:
        raise ValueError("Archived relative task paths cannot contain parent traversal ('..')")
    if requested.is_absolute() and not (requested / "task.yaml").is_file():
        parts = requested.parts
        positions = [i for i, part in enumerate(parts) if part == "benchmark"]
        if positions:
            key = Path(*parts[positions[-1] + 1:]).as_posix()
    # New keys are rooted in the repository even when TEB_TASKS_DIR selects a
    # different collection. Bare legacy paths retain the old explicit override.
    canonical = bool(meta.get("task_key")) or len(Path(key).parts) > 1
    if meta.get("task_key") and not Path(key).is_absolute():
        parts = Path(key).parts
        relative = Path(*parts[1:]) if parts and parts[0] == "benchmark" else Path(key)
        key = str(repository / "benchmark" / relative)
    gold = meta.get("gold_path")
    if gold and not Path(gold).is_absolute() and ".." in Path(gold).parts:
        raise ValueError("Archived relative gold paths cannot contain parent traversal ('..')")
    gold_dir = (repository / gold).resolve() if gold else None
    task = load_task(key, tasks_dir=repository / "benchmark" if canonical else None, gold_dir=gold_dir)
    if meta.get("task_id") and task.task_id != meta["task_id"]:
        raise ValueError(f"Archived task ID {meta['task_id']!r} does not match package {task.task_id!r}")
    differences = []
    if meta.get("task_version") is not None and int(meta["task_version"]) != task.version:
        differences.append("task_version")
    expected = meta.get("task_hashes")
    if expected is not None:
        if not isinstance(expected, dict):
            raise ValueError("Run task_hashes must be an object")
        actual = task_identity(task)["task_hashes"]
        differences.extend(name for name, value in expected.items() if name not in actual or actual[name] != value)
    if differences and not allow_changed:
        raise ValueError(
            "Archived task/grading sources have changed: " + ", ".join(differences)
            + ". Restore the recorded version, or explicitly allow changed-task re-evaluation."
        )
    return task
