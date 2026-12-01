"""Build-time: execute a task's reference path (gold_calls.yaml) in a real run and record it as the gold path.

    python3 utils/gold.py --task <task_id>

Each call: {tool, args, necessity: must|may, produces: [checkpoint ids], note}. The last call is submit_answer.
An argument string of the exact form "{{N.key}}" is replaced, before the call, by field `key` of the JSON that call N
(1-based) printed, e.g. "{{4.saved_to}}" for the random _teb/ file name of a render_page or zoom output.
Writes benchmark/<task>/gold/gold_path.jsonl (the server step log) and gold_summary.json (step counts, checker
result); the run itself is archived under results/ like any other run. This is NOT part of an evaluation — gold is
assumed correct at eval time; this just (re)generates the committed step-count baseline when a task is built.
"""

import json
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make the runner package importable from anywhere

from runner import config  # noqa: E402
from runner.container import TaskEnvironment, tools_request
from runner.evaluate import evaluate_run
from runner.taskspec import Task


_REF = re.compile(r"^\{\{(\d+)\.([A-Za-z_][A-Za-z0-9_]*)\}\}$")


def _resolve(value, replies: list[dict]):
    """Substitute "{{N.key}}" strings with the value printed by call N (see module docstring)."""
    if isinstance(value, dict):
        return {k: _resolve(v, replies) for k, v in value.items()}
    if isinstance(value, list):
        return [_resolve(v, replies) for v in value]
    if isinstance(value, str) and (m := _REF.match(value)):
        text = replies[int(m.group(1)) - 1].get("text") or ""
        return json.loads(text[text.index("{"):])[m.group(2)]
    return value


def run_gold(task: Task) -> dict:
    calls = task.gold_calls()
    run_id = f"gold--{task.task_id}--{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}"
    out_dir = config.RESULTS_DIR / run_id
    out_dir.mkdir(parents=True)
    env = TaskEnvironment.create(run_id, task, None)
    failures, replies = [], []
    try:
        for index, call in enumerate(calls, 1):
            args = _resolve(call.get("args", {}), replies)
            reply = tools_request(f"/v1/tools/{call['tool']}", {"args": args}, run_id=run_id)
            replies.append(reply)
            if not reply.get("ok"):
                failures.append({"call": index, "tool": call["tool"], "error": reply.get("error")})
    finally:
        state = env.close(out_dir / "final")
    steps_log = config.SERVER_LOGS / "runs" / run_id / "steps.jsonl"
    shutil.copy(steps_log, out_dir / "steps.jsonl")
    shutil.copy(steps_log, task.gold_path_log)
    counted = [c for c in calls if c["tool"] != "submit_answer"]
    summary = {"run_id": run_id, "steps_counted": len(counted),
               "steps_must": sum(1 for c in counted if c.get("necessity", "must") == "must"),
               "failures": failures, "finished": state.get("finished")}
    (task.gold_dir / "gold_summary.json").write_text(json.dumps(summary, indent=2))
    (out_dir / "run.json").write_text(json.dumps({"run_id": run_id, "task_id": task.task_id, "model": "gold",
                                                  "harness": "gold_calls.yaml", "end_reason": state.get("finished")},
                                                 indent=2))
    evaluation = evaluate_run(out_dir, task)
    summary["check"] = {"success": evaluation["success"], "score": evaluation["score"],
                        "steps": evaluation["steps"]}
    (task.gold_dir / "gold_summary.json").write_text(json.dumps(summary, indent=2))
    return {**summary, "evaluation": evaluation}


def main() -> None:
    import argparse
    from runner.taskspec import load_task
    parser = argparse.ArgumentParser(prog="python3 utils/gold.py")
    parser.add_argument("--task", required=True)
    task = load_task(parser.parse_args().task)
    result = run_gold(task)
    print(json.dumps({k: v for k, v in result.items() if k != "evaluation"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
