"""Supported dataset, run, diagnosis and archive entry points: python -m runner --help."""

import argparse
import json
import logging
import subprocess
import sys
import time
import uuid
from pathlib import Path

from runner import config
from runner.outcomes import RETRY_POLICY, comparison_stratum

log = logging.getLogger("runner")


def _ensure_server() -> None:
    from runner import runner
    if runner.server_ready():
        return
    log.info("Starting teb-tools with Docker Compose…")
    subprocess.run(["docker", "compose", "up", "-d", "teb-tools"], cwd=config.TEB_ROOT, check=True)
    for _ in range(60):
        if runner.server_ready():
            return
        time.sleep(2)
    raise RuntimeError("teb-tools unavailable; check `docker compose logs teb-tools`")


def _selection(args) -> list[str]:
    from runner.suites import load_suite
    if args.suite:
        return [t["key"] for t in load_suite(args.suite)]
    if args.task == "all":
        return [t["key"] for t in load_suite("teb191")]
    keys = list(dict.fromkeys(t.strip() for t in (args.task or "").split(",") if t.strip()))
    if not keys:
        raise ValueError("Select --suite or --task")
    return keys


def _summary(results: list[dict], wall_s: float) -> dict:
    attempted = len(results)
    pending = sum(r.get("status") in {"running", "pending"} for r in results)
    completed = sum(r.get("status") not in {"error", "running", "pending"} for r in results)
    passed = sum(bool(r.get("success")) for r in results)
    result = {"attempted": attempted, "completed": completed, "errors": attempted - completed - pending,
              "pending": pending,
              "passed": passed, "pass_rate": passed / attempted if attempted else None,
              "scored": sum(r.get("success") is not None for r in results),
              "efficiency_available": sum(r.get("redundant_rate") is not None for r in results),
              "infrastructure_errors": sum(bool(r.get("infrastructure_error")) for r in results),
              "wall_s": round(wall_s, 2), "runs": results}
    strata, endings = {}, {}
    for row in results:
        key = comparison_stratum(row)
        group = strata.setdefault(key, {"configuration": json.loads(key), "attempted": 0, "passed": 0})
        group["attempted"] += 1
        group["passed"] += bool(row.get("success"))
        reason = row.get("end_reason") or "unknown"
        endings[reason] = endings.get(reason, 0) + 1
    result["strata"] = [{**s, "pass_rate": s["passed"] / s["attempted"]} for s in strata.values()]
    result["end_reasons"] = endings
    log.info("SUMMARY: %d/%d passed, %d unscored/error attempts, %.1fs total", passed, attempted,
             result["errors"], wall_s)
    return result


def _run(args) -> int:
    from runner.taskspec import load_task, task_identity
    from runner.policy import run_policy
    if args.runs < 1:
        raise ValueError("--runs must be at least 1")
    keys = _selection(args)
    # Resolve and validate every requested task before starting Docker or spending API tokens.
    if args.suite or args.task == "all":
        from runner.suites import load_suite
        records = load_suite(args.suite or "teb191")
        tasks = [load_task(str(config.TEB_ROOT / "benchmark" / row["key"])) for row in records]
        for task, row in zip(tasks, records):
            if task.task_id != row["task_id"]:
                raise ValueError(f"Suite identity mismatch: {row['key']}")
    else:
        tasks = [load_task(key) for key in keys]
    plans = [{**task_identity(t), "max_steps": t.max_steps, "max_minutes": t.max_minutes,
              "protocol": run_policy(t, args.protocol)} for t in tasks]
    if args.dry_run:
        print(json.dumps({"model": args.model, "suite": args.suite, "runs_per_task": args.runs,
                          "jobs": len(tasks) * args.runs, "tasks": plans}, ensure_ascii=False, indent=2))
        return 0
    from runner import runner
    out = (args.out or config.RESULTS_DIR).resolve()
    out.mkdir(parents=True, exist_ok=True)
    batch_id = "batch-" + uuid.uuid4().hex[:16]
    batch_path = out / (batch_id + ".json")
    started = time.perf_counter()
    results = []
    def save_batch():
        summary = _summary(results, time.perf_counter() - started)
        planned = len(tasks) * args.runs
        summary.update(schema_version=2, batch_id=batch_id, suite=args.suite, model=args.model,
                       planned=planned, protocol_requested=args.protocol, tasks=plans, retry_policy=RETRY_POLICY,
                       coverage=len(results) / planned, complete=len(results) == planned and not summary["pending"],
                       passed_per_planned=summary["passed"] / planned)
        batch_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
        return summary
    save_batch()  # preserve the preregistered selection even if server startup fails
    _ensure_server()
    for task in tasks:
        for replicate in range(1, args.runs + 1):
            run_id = runner.new_run_id(task, args.model)
            log.info("%s (%s)", task.task_id, run_id)
            results.append({"run_id": run_id, "task_id": task.task_id, "model": args.model,
                            "status": "running", "success": None, "score": None,
                            "end_reason": "in_progress", "protocol": run_policy(task, args.protocol),
                            "budgets": {"max_steps": task.max_steps, "max_minutes": task.max_minutes},
                            "batch_id": batch_id, "replicate": replicate})
            save_batch()  # hard interruption still leaves this started attempt in the denominator
            try:
                result = runner.run_task(task, args.model, run_id=run_id, out_root=out, protocol=args.protocol,
                                         batch_id=batch_id, replicate=replicate)
            except Exception as exc:
                meta_path = out / run_id / "run.json"
                meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
                error = meta.get("error") or type(exc).__name__
                log.error("%s: %s", task.task_id, error)
                result = {"run_id": run_id, "task_id": task.task_id, **task_identity(task),
                          "model": args.model, "status": "error", "success": None,
                          "score": None, "error": error, "scoring_status": "unavailable",
                          "end_reason": meta.get("end_reason", "infrastructure_error"),
                          "infrastructure_error": meta.get("infrastructure_error", True),
                          "protocol": run_policy(task, args.protocol), "budgets": {"max_steps": task.max_steps, "max_minutes": task.max_minutes},
                          "batch_id": batch_id, "replicate": replicate}
            results[-1] = result
            summary = save_batch()
    print(f"Batch report: {batch_path}")
    return 1 if summary["errors"] else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m runner")
    sub = parser.add_subparsers(dest="command", required=True)
    p_list = sub.add_parser("list", help="list fixed suites or tasks in one suite")
    p_list.add_argument("--suite")
    p_list.add_argument("--json", action="store_true")
    p_run = sub.add_parser("run", help="run a model against an explicit task selection")
    p_run.add_argument("--model", required=True, help="provider/model configured in your opencode config")
    selection = p_run.add_mutually_exclusive_group(required=True)
    selection.add_argument("--suite", help="task suite: teb191")
    selection.add_argument("--task", help="canonical task key, comma-separated keys, or all (=teb191)")
    p_run.add_argument("--runs", type=int, default=1)
    p_run.add_argument("--out", type=Path)
    p_run.add_argument("--protocol", choices=["task", "local-only", "online"], default="task")
    p_run.add_argument("--dry-run", action="store_true", help="validate selection without Docker/model calls")
    p_eval = sub.add_parser("evaluate", help="re-score a complete run into a separate file")
    p_eval.add_argument("run_dir", type=Path)
    p_eval.add_argument("--allow-changed", action="store_true", help="explicitly permit task/checker hash drift")
    p_eval.add_argument("--out", type=Path, help="default: RUN_DIR/reevaluation.json; must not already exist")
    p_doctor = sub.add_parser("doctor", help="read-only prerequisite checks")
    p_doctor.add_argument("--profile", choices=["data", "run"], default="data")
    mode = p_doctor.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true")
    mode.add_argument("--live", action="store_true")
    p_doctor.add_argument("--json", action="store_true")
    sub.add_parser("cleanup", help="remove ALL task containers; only run when no benchmark job is active")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        if args.command == "list":
            from runner.suites import list_suites, load_suite
            rows = load_suite(args.suite) if args.suite else list_suites()
            if args.json:
                print(json.dumps(rows, ensure_ascii=False, indent=2))
            else:
                for row in rows:
                    print(f"{row['key']}\t{row['task_id']}\t{row['group']}" if args.suite else
                          f"{row['name']}\t{row['count']}\t{row['description']}")
        elif args.command == "run":
            return _run(args)
        elif args.command == "doctor":
            from utils.doctor import main as doctor
            return doctor(["--profile", args.profile, "--live" if args.live else "--offline"] +
                          (["--json"] if args.json else []))
        elif args.command == "evaluate":
            from runner.taskspec import load_archived_task
            from runner.evaluate import evaluate_run
            run_dir = args.run_dir.resolve()
            meta = json.loads((run_dir / "run.json").read_text())
            task = load_archived_task(meta, allow_changed=args.allow_changed)
            required = ["final", "snapshots", "steps.jsonl", "session.json"]
            missing = [name for name in required if not (run_dir / name).exists()]
            if missing:
                raise ValueError("Incomplete run archive (missing " + ", ".join(missing) + "); re-scoring needs the complete run directory.")
            output = (args.out or run_dir / "reevaluation.json").resolve()
            if output.exists():
                raise FileExistsError(f"Refusing to overwrite {output}; choose a new --out path")
            result = evaluate_run(run_dir, task, output_path=output, allow_changed=args.allow_changed)
            print(json.dumps(result, ensure_ascii=False, indent=2))
        elif args.command == "cleanup":
            from runner.container import cleanup_stale
            print(cleanup_stale())
        return 0
    except (ValueError, OSError, RuntimeError, KeyError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
