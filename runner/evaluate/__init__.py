"""Score a finished run directory into three metrics: correctness, step count, redundancy rate.

- correctness: the task's checker (gold/<task>/checker.py, or default field comparison). success -> score 1.0, else 0.0.
- steps: number of tool calls the model made (submit_answer excluded).
- redundancy: each step labelled against the evidence graph (gold/<task>/evidence.yaml) as 有效/冗余/重复/错误;
  redundant_rate = (steps that are not 有效) / steps  =  (冗余 + 重复 + 错误) / total.
"""

import json
from pathlib import Path

from runner.efficiency.match_steps import label_run
from runner.efficiency.session_steps import load_session_steps
from runner.evaluate.checker import CheckContext, as_dict, load_submission, run_checker
from runner.taskspec import Task, task_identity


def _load_steps(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().split("\n") if line.strip()]  # not splitlines(): U+0085 / U+2028 in tool output are not line breaks


def _redundancy(run_dir: Path, task: Task, archive: dict | None = None) -> dict:
    """Label every tool step against the task's evidence graph. Falls back to a bare step count
    (no redundancy) when the graph is missing or cannot be evaluated."""
    graph = task.gold_dir / "evidence.yaml"
    steps = [s for s in _load_steps(run_dir / "steps.jsonl") if s.get("tool") != "submit_answer"] if archive is None or archive.get("steps") else []
    if archive is not None and not all(archive.get(k) for k in
            ("run_closed", "final_snapshot", "final", "snapshots", "session", "steps")):
        try:
            session_steps = load_session_steps(run_dir) if archive.get("session") else None
        except (OSError, ValueError, TypeError, AttributeError):
            session_steps = None
        source = "session.json" if session_steps is not None else "steps.jsonl" if archive.get("steps") else None
        observed = [s for s in session_steps if s.get("tool") != "submit_answer"] if session_steps is not None else steps
        return {"steps": len(observed) if source else None, "source": source,
                "effective": None, "redundant": None, "redundant_rate": None, "labels": {},
                "note": "incomplete archive: no comparable redundancy rate; server-only count may omit rejected calls"}
    if not graph.exists():
        return {"steps": len(steps), "effective": None, "redundant": None, "redundant_rate": None,
                "labels": {}, "note": "no evidence graph"}
    try:
        labelled = label_run(graph, run_dir)
    except (Exception, SystemExit) as exc:  # a broken graph must not break correctness scoring
        return {"steps": len(steps), "effective": None, "redundant": None, "redundant_rate": None,
                "labels": {}, "note": f"evidence labelling failed: {exc}"}
    rows = labelled["rows"]
    total = len(rows)
    if labelled.get("unknown_rules"):
        return {"steps": total, "effective": None, "redundant": None, "redundant_rate": None,
                "labels": labelled["counts"], "source": labelled["source"],
                "unknown_rules": labelled["unknown_rules"],
                "note": "incomplete state: rule outcomes are unknown; diagnostic labels are not a valid redundancy rate"}
    effective = sum(1 for r in rows if r["label"] == "有效")
    redundant = total - effective
    return {"steps": total, "effective": effective, "redundant": redundant,
            "redundant_rate": round(redundant / total, 4) if total else None,
            "labels": labelled["counts"], "source": labelled["source"],
            "unmatched_nodes": labelled["unmatched"]}


def _jsonable(value):
    """A checker may leave a set in its details; writing evaluation.json failed and the run became a scoring_error. Sets are written as sorted lists."""
    if isinstance(value, (set, frozenset)):
        return sorted(value, key=repr)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def evaluate_run(run_dir: Path, task: Task, output_path: Path | None = None,
                 allow_changed: bool = False) -> dict:
    meta = json.loads((run_dir / "run.json").read_text()) if (run_dir / "run.json").exists() else {}
    identity = task_identity(task)
    old_hashes = meta.get("task_hashes")
    if old_hashes and old_hashes != identity["task_hashes"] and not allow_changed:
        raise ValueError("Archived task hashes differ from current files; explicitly allow changed scoring inputs")
    final_dir = run_dir / "final"
    archive = meta.get("archive")
    answer = load_submission(final_dir) if archive is None or archive.get("final") else None
    # Custom checkers can depend on ctx.steps. Without that input their answer is unknown.
    can_check = archive is None or (archive.get("final") and archive.get("run_closed") and
                                    (archive.get("steps") or not task.checker_path.exists()))
    check = None
    if can_check:
        ctx = CheckContext(answer=answer, final_dir=final_dir,
                           steps=_load_steps(run_dir / "steps.jsonl") if archive is None or archive.get("steps") else [],
                           gold=task.gold_answer(), task=task)
        check = run_checker(ctx, task.checker_path)
    eff = _redundancy(run_dir, task, archive)
    result = {
        "run_id": meta.get("run_id", run_dir.name), "task_id": task.task_id, "task_version": task.version,
        "task_key": identity["task_key"], "scoring_inputs": identity,
        "identity_verified": bool(old_hashes and old_hashes == identity["task_hashes"]),
        "changed_scoring_inputs_allowed": allow_changed,
        "protocol": meta.get("protocol"), "budgets": meta.get("budgets"),
        "batch_id": meta.get("batch_id"), "replicate": meta.get("replicate"),
        "retry_policy": meta.get("retry_policy"), "archive": archive,
        "termination": meta.get("termination"), "infrastructure_error": meta.get("infrastructure_error", False),
        "model": meta.get("model"), "harness": meta.get("harness"),
        "submitted": answer is not None,
        # the three headline metrics
        "success": check.success if check else None,
        "score": (1.0 if check.success else 0.0) if check else None,
        "scoring_status": "unavailable" if check is None else "complete" if eff["redundant_rate"] is not None else "partial",
        "steps": eff["steps"], "redundant_rate": eff["redundant_rate"],
        # detail
        "efficiency": eff, "checker_score": check.score if check else None,
        "check": as_dict(check) if check else {"unavailable": "required correctness inputs were not completely archived"},
        "usage": meta.get("usage"), "wall_s": meta.get("wall_s"), "end_reason": meta.get("end_reason"),
    }
    (output_path or run_dir / "evaluation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2,
                                                                     default=_jsonable) + "\n")
    return result
