#!/usr/bin/env python3
"""Replay ONE task's reference path (gold/gold_calls.yaml) through the real environment and check it -- no model.

This is the environment acceptance test of a machine (and of a concurrency level): every task container, tool-server
call, environment/verifier image and checker of the task runs exactly as in a model run, but the calls come from the
reference path, so it costs no API tokens. Run it for a whole suite with `utils/run_parallel.py --mode reference`.

    python -B utils/replay_reference.py --task adapted/finch_five_year --out results/reference/<dir> \
        [--label-root /path/to/frozen/release] [--max-call-seconds 290]

Writes <out>/<run_id>/ (run.json, steps.jsonl, final/, evaluation.json, labels.json, replay.json). The task passes when
  * every call returned ok, the run closed cleanly and the archive is complete,
  * the checker gives success and score 1.0,
  * the labeller (of --label-root, default this repository) labels every `necessity: must` call 有效,
  * no call took longer than --max-call-seconds (opencode aborts any tool call after 300 s in a model run).
Exit code 0 = pass, 1 = fail, 2 = could not run. Nothing under benchmark/ is modified (utils/gold.py, which rewrites
gold_path.jsonl, is only imported for its "{{N.key}}" argument substitution).
"""

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
import uuid
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from runner import config  # noqa: E402
from runner.container import TaskEnvironment, tools_request  # noqa: E402
from runner.evaluate import evaluate_run  # noqa: E402
from runner.taskspec import load_task, task_identity  # noqa: E402

_spec = importlib.util.spec_from_file_location("teb_gold", REPO / "utils" / "gold.py")
_gold = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_gold)
resolve_refs = _gold._resolve

# Labelling runs in a separate interpreter rooted at --label-root, so a frozen release folder labels with its own
# runner/efficiency and graphs (and rule helper modules of different tasks never share one process).
LABEL_CODE = r"""
import json, sys
from pathlib import Path
root, graph, run_dir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path[:0] = [str(root), str(root / "runner" / "efficiency")]
from match_steps import label_run
res = label_run(graph, run_dir)
rows = [{"step": r.get("step"), "tool": r.get("tool"), "label": r.get("label"), "nodes": sorted(r.get("nodes") or [])}
        for r in res["rows"]]
print(json.dumps({"rows": rows, "counts": res.get("counts"), "unmatched": sorted(res.get("unmatched") or []),
                  "unknown_rules": sorted(res.get("unknown_rules") or [])}, ensure_ascii=False, default=str))
"""


def label(label_root: Path, task_key_path: str, run_dir: Path) -> dict:
    graph = label_root / "benchmark" / task_key_path / "gold" / "evidence.yaml"
    proc = subprocess.run([sys.executable, "-I", "-B", "-c", LABEL_CODE, str(label_root), str(graph), str(run_dir)],
                          cwd=label_root, capture_output=True, text=True, timeout=1800,
                          env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    if proc.returncode != 0:
        raise RuntimeError(f"labeller failed: {proc.stderr[-1500:]}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--task", required=True, help="canonical task key, e.g. adapted/finch_five_year or kg_sparql_v1")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--label-root", type=Path, default=REPO, help="tree whose runner/ + graphs label the replay")
    ap.add_argument("--max-call-seconds", type=float, default=290.0)
    ap.add_argument("--tool-timeout", type=float, default=900.0, help="HTTP timeout per call (the runner's is 900 s)")
    args = ap.parse_args()

    task = load_task(args.task)
    identity = task_identity(task)
    key_path = identity["task_key"]
    run_id = f"ref-{hashlib.sha1(key_path.encode()).hexdigest()[:8]}-{uuid.uuid4().hex[:12]}"
    out = args.out.resolve() / run_id
    out.mkdir(parents=True)
    calls = task.gold_calls()
    started = time.time()
    replies, timings, failures = [], [], []
    meta = {"run_id": run_id, "task_id": task.task_id, "task_key": key_path, "task_path": key_path,
            "task_version": task.version, "task_hashes": identity["task_hashes"], "model": "reference-replay",
            "harness": "gold_calls.yaml (utils/replay_reference.py)", "tools_url": config.TOOLS_URL,
            "status": "initializing", "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (out / "run.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    try:
        env = TaskEnvironment.create(run_id, task, None)
        meta.update(status="running", checkpoint_image=env.image, checkpoint_image_id=env.image_id)
        state = None
        try:
            for index, call in enumerate(calls, 1):
                call_args = resolve_refs(call.get("args", {}), replies)
                t0 = time.time()
                reply = tools_request(f"/v1/tools/{call['tool']}", {"args": call_args}, run_id=run_id,
                                      timeout=args.tool_timeout)
                timings.append({"call": index, "tool": call["tool"], "seconds": round(time.time() - t0, 1)})
                replies.append(reply)
                if not reply.get("ok"):
                    failures.append({"call": index, "tool": call["tool"], "error": reply.get("error")})
        finally:
            state = env.close(out / "final")
        shutil.copy(config.SERVER_LOGS / "runs" / run_id / "steps.jsonl", out / "steps.jsonl")
        # same check as runner.run_task's copy_log: the checker only runs when the step log is archived and valid
        steps_ok = all(isinstance(json.loads(line), dict)
                       for line in (out / "steps.jsonl").read_text().split("\n") if line.strip())
        archive = dict(state.get("archive") or {}, steps=steps_ok)
        meta.update(status="evaluating", end_reason=state.get("finished"), archive=archive,
                    archive_errors=state.get("archive_errors"),
                    infrastructure_error=bool(state.get("archive_errors")) or not steps_ok)
        (out / "run.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
        evaluation = evaluate_run(out, task)
        (out / "evaluation.json").write_text(json.dumps(evaluation, ensure_ascii=False, indent=2))
        labels = label(args.label_root.resolve(), key_path, out)
        (out / "labels.json").write_text(json.dumps(labels, ensure_ascii=False, indent=1))
    except Exception as exc:  # noqa: BLE001  -- record and report; the launcher classifies it as an environment failure
        meta.update(status="error", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc()[-4000:])
        (out / "run.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
        (out / "replay.json").write_text(json.dumps({"task": key_path, "run_id": run_id, "ok": False,
                                                     "error": meta["error"], "timings": timings,
                                                     "failures": failures}, ensure_ascii=False, indent=1))
        print(f"REPLAY ERROR {key_path}: {meta['error']}", file=sys.stderr)
        return 2

    graded = [c for c in calls if c["tool"] != "submit_answer"]
    rows = labels["rows"]
    must_bad = [{"call": i, "tool": c["tool"], "label": r.get("label")}
                for i, (c, r) in enumerate(zip(graded, rows), 1)
                if c.get("necessity", "must") == "must" and r.get("label") != "有效"]
    slow = [t for t in timings if t["seconds"] > args.max_call_seconds]
    ok = (not failures and evaluation.get("success") is True and evaluation.get("checker_score") in (1, 1.0)
          and len(rows) == len(graded) and not must_bad and not slow and not meta.get("infrastructure_error"))
    summary = {"task": key_path, "run_id": run_id, "ok": ok, "wall_s": round(time.time() - started, 1),
               "success": evaluation.get("success"), "checker_score": evaluation.get("checker_score"),
               "calls": len(graded), "labelled_steps": len(rows), "failures": failures,
               "must_not_effective": must_bad, "slow_calls": slow,
               "max_call_seconds": max((t["seconds"] for t in timings), default=0.0),
               "label_counts": labels.get("counts"), "unknown_rules": labels.get("unknown_rules"),
               "label_root": str(args.label_root.resolve()), "tools_url": config.TOOLS_URL, "timings": timings}
    meta.update(status="complete", finished=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    (out / "run.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    (out / "replay.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print(("PASS " if ok else "FAIL ") + json.dumps({k: summary[k] for k in
          ("task", "success", "checker_score", "calls", "must_not_effective", "slow_calls", "max_call_seconds",
           "failures", "wall_s")}, ensure_ascii=False))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
