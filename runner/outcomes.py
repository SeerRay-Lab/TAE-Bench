"""Termination attribution is independent of correctness and archive completeness."""

import json
from pathlib import Path


RETRY_POLICY = {
    "version": 1,
    "automatic_whole_task_retries": 0,
    "denominator": "all planned attempts; interrupted batches also report planned coverage",
    "manual_reruns": "separate diagnostic batch; never replace a primary attempt",
    "provider_internal_retries": "harness/provider controlled, within the original task time budget",
}


def structured_errors(run_dir: Path) -> list[dict]:
    """Retain error class/status only. Never copy provider messages, bodies or headers."""
    errors = []
    events = run_dir / "events.jsonl"
    if events.exists():
        for line in events.read_text(errors="replace").splitlines():
            try:
                event = json.loads(line)
            except (ValueError, TypeError):
                continue
            if isinstance(event, dict) and event.get("type") == "error":
                errors.append(event.get("error"))
    session = run_dir / "session.json"
    if session.exists():
        try:
            errors.extend(m.get("info", {}).get("error") for m in json.loads(session.read_text()).get("messages", []))
        except (ValueError, TypeError, AttributeError):
            pass
    result = []
    for error in errors:
        if not isinstance(error, dict):
            continue
        name = error.get("name")
        if not isinstance(name, str):
            continue
        # Names emitted by the pinned harness; arbitrary remote strings are not metadata.
        known = {"APIError", "ProviderAuthError", "MessageOutputLengthError", "ContextOverflowError",
                 "MessageAbortedError", "UnknownError"}
        entry = {"name": name if name in known else "UnrecognisedError"}
        data = error.get("data") or {}
        status = data.get("statusCode") if isinstance(data, dict) else None
        if isinstance(status, int):
            entry["status_code"] = status
        if entry not in result:
            result.append(entry)
    return result


def termination(result, state: dict, run_dir: Path, harness_exception: str | None = None) -> dict:
    errors = structured_errors(run_dir)
    if result is not None and getattr(result, "stopped_after_finish", None):
        reason = state.get("finished") or result.stopped_after_finish   # stopped by us after the run was over
    elif result is not None and result.timed_out:
        reason = "timeout"
    elif any(e["name"] in {"APIError", "ProviderAuthError"} for e in errors):
        reason = "provider_error"
    elif harness_exception or (result is not None and result.exit_code != 0):
        reason = "harness_error"
    elif result is None or result.session_path is None:
        reason = "session_export_error"
    else:
        reason = state.get("finished") or "stopped"
    return {"end_reason": reason, "termination": {"reason": reason, "structured_errors": errors,
            "harness_exception": harness_exception, "server_finished": state.get("finished")}}


def comparison_stratum(result: dict) -> str:
    """Do not silently combine protocol versions, tool sets or budgets."""
    protocol = result.get("protocol") or {}
    return json.dumps({"version": protocol.get("version", "unknown"),
                       "name": protocol.get("name", "unknown"), "network": protocol.get("network"),
                       "allowed_tools": sorted(protocol.get("allowed_tools") or []),
                       "budgets": result.get("budgets")}, sort_keys=True, ensure_ascii=False)
