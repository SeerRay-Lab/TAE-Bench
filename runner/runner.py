"""Run, archive and evaluate one task. Failed attempts remain inspectable in run.json."""

import hashlib
import json
import re
import shutil
import subprocess
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from runner import config
from runner.container import TaskEnvironment, tools_request
from runner.evaluate import evaluate_run
from runner.harness import opencode
from runner.policy import run_policy
from runner.outcomes import RETRY_POLICY, termination
from runner.taskspec import Task, task_identity


def new_run_id(task: Task, model_id: str) -> str:
    prefix = re.sub(r"[^a-z0-9-]", "-", task.task_id.lower()).strip("-")[:20] or "task"
    key = hashlib.sha256(f"{task.materials_dir.parent}:{model_id}".encode()).hexdigest()[:8]
    return f"{prefix}-{key}-{uuid.uuid4().hex[:16]}"  # + teb-task- fits the 63-char DNS limit


def _revision() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=config.TEB_ROOT,
                                       stderr=subprocess.DEVNULL, text=True, timeout=5).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def run_task(task: Task, model: str, run_id: str | None = None,
             out_root: Path | None = None, protocol: str = "task",
             batch_id: str | None = None, replicate: int = 1) -> dict:
    run_id = run_id or new_run_id(task, model)
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,53}", run_id):
        raise ValueError("run_id must be a safe identifier of at most 54 characters")
    out_dir = (out_root or config.RESULTS_DIR).resolve() / run_id
    out_dir.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    meta = {"schema_version": 3, "run_id": run_id, "task_id": task.task_id, **task_identity(task),
            "model": model, "harness": opencode.NAME, "repository_commit": _revision(),
            "started": datetime.now(timezone.utc).isoformat(), "status": "initializing",
            "batch_id": batch_id, "replicate": replicate, "retry_policy": RETRY_POLICY,
            "budgets": {"max_steps": task.max_steps, "max_minutes": task.max_minutes}}

    def save():
        meta["wall_s"] = round(time.perf_counter() - started, 2)
        (out_dir / "run.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")

    save()
    env = None
    state = {}
    stage = "initialization"

    def copy_log():
        try:
            shutil.copy(config.SERVER_LOGS / "runs" / run_id / "steps.jsonl", out_dir / "steps.jsonl")
            for line in (out_dir / "steps.jsonl").read_text().split("\n"):
                if line.strip() and not isinstance(json.loads(line), dict):
                    raise ValueError("Invalid step record")
            meta.setdefault("archive", {})["steps"] = True
        except (OSError, ValueError) as exc:
            meta.setdefault("archive", {})["steps"] = False
            meta["log_export_error"] = f"{type(exc).__name__}: {exc}"

    try:
        policy = run_policy(task, protocol)
        meta["protocol"] = policy
        save()
        env = TaskEnvironment.create(run_id, task, task.max_steps, policy=policy)
        meta.update(status="running", checkpoint_image=env.image, checkpoint_image_id=env.image_id,
                    tools_health_before=env.health_before)
        save()
        stage = "execution"
        result, harness_exception = None, None
        try:
            result = opencode.run(task.prompt, run_id, model, out_dir, timeout_s=task.max_minutes * 60,
                                  allowed_tools=policy["allowed_tools"])
            meta.update(harness_exit=result.exit_code, timed_out=result.timed_out,
                        session_export_error=getattr(result, "session_export_error", None),
                        usage=opencode.usage(result.session_path) if result.session_path else None)
        except Exception as exc:
            harness_exception = type(exc).__name__
            meta["harness_error"] = harness_exception
        finally:
            state = env.close(out_dir / "final", strict=False)
            env = None
        meta.update(termination(result, state, out_dir, harness_exception))
        meta.update(archive=state["archive"], archive_errors=state["archive_errors"],
                    infrastructure_error=bool(state["archive_errors"]), steps=state.get("steps"))
        meta["closure"] = {key: state.get(key) for key in ("settled", "in_flight", "dispatch_errors", "close_error")}
        meta["archive"]["session"] = bool(result and result.session_path and result.session_path.is_file())
        copy_log()
        meta["infrastructure_error"] |= not meta["archive"]["steps"]
        try:
            meta["tools_health_after"] = tools_request("/health", timeout=10)
        except Exception as exc:
            meta["tools_health_after"] = {"unavailable": type(exc).__name__}
        meta["status"] = "evaluating"
        save()
        stage = "scoring"
        evaluation = evaluate_run(out_dir, task)
        status = "complete" if evaluation["success"] is not None else "error"
        meta.update(status=status, scoring_status=evaluation["scoring_status"],
                    finished=datetime.now(timezone.utc).isoformat())
        save()
        evaluation["status"] = status
        (out_dir / "evaluation.json").write_text(json.dumps(evaluation, ensure_ascii=False, indent=2) + "\n")
        return evaluation
    except Exception as exc:
        if env is not None:
            try:
                env.destroy()
            except Exception:
                pass
        if not (out_dir / "steps.jsonl").exists():
            copy_log()
        # Preserve the execution cause if scoring itself failed.
        if stage != "scoring":
            meta["end_reason"] = "infrastructure_error"
            meta["infrastructure_error"] = True
        meta.update(status="error", scoring_status="unavailable", error_stage=stage,
                    error=(type(exc).__name__ if isinstance(exc, subprocess.CalledProcessError)
                           else f"{type(exc).__name__}: {exc}"),
                    finished=datetime.now(timezone.utc).isoformat())
        save()
        raise


def server_ready() -> bool:
    try:
        return tools_request("/health", timeout=10).get("status") == "ok"
    except (OSError, ValueError):
        return False
