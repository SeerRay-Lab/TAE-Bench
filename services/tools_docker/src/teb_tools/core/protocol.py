"""Benchmark protocol applied to every tool call, independent of the transport (MCP or REST).

- runs: a registered run owns a workspace root, a task container, a step budget and an answer schema;
- steps: every call of a run gets the next step number (failed calls too) and its output starts with [step N];
- errors: ToolError codes carry blame (model / env / control); control errors do not consume a step;
- output: text longer than MAX_LINES / MAX_BYTES is truncated, the full text saved under _teb/outputs/;
- log: one record per call in logs/runs/<run_id>/steps.jsonl.
"""

import contextvars
import json
import types
import typing
import os
import secrets
import shutil
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import ValidationError, validate_call

from teb_tools.core import config, remote, snapshots, workspace
from teb_tools.core.errors import ToolError
from teb_tools.core.registry import TOOLS
from teb_tools.core.result import ToolResult, encode_for_model
from teb_tools.core.trajectory import MAX_LOGGED_OUTPUT_CHARS, channel_var, log_step, run_id_var, run_log_dir

MAX_LINES = 2000
MAX_BYTES = 50 * 1024
RUNS_SUBDIR = "runs"


@dataclass
class Run:
    run_id: str
    root: Path | None = None          # None: not registered (TEB_ALLOW_LOCAL=1 only): the server workspace
    exec_url: str | None = None       # execution service of the task container
    exec_token: str | None = None
    max_steps: int | None = None
    answer_schema: dict | None = None
    allowed_tools: frozenset[str] | None = None
    registered: bool = False
    step: int = 0
    finished: str | None = None       # submitted | budget | closed
    snapshot_index: dict | None = None  # file signatures after the last step (see core/snapshots.py)
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    closing: bool = False
    in_flight: int = 0
    dispatch_errors: int = 0
    condition: threading.Condition = field(init=False, repr=False)

    def __post_init__(self):
        self.condition = threading.Condition(self.lock)

    def public(self) -> dict:
        return {"run_id": self.run_id, "registered": self.registered, "steps": self.step, "finished": self.finished,
                "max_steps": self.max_steps, "root": str(self.root) if self.root else None,
                "allowed_tools": sorted(self.allowed_tools) if self.allowed_tools is not None else None,
                "in_flight": self.in_flight, "closing": self.closing,
                "dispatch_errors": self.dispatch_errors,
                "settled": self.closing and self.in_flight == 0 and self.dispatch_errors == 0}


RUNS: dict[str, Run] = {}
_runs_lock = threading.Lock()
current_run: contextvars.ContextVar[Run | None] = contextvars.ContextVar("teb_run", default=None)


def get_run(run_id: str) -> Run:
    with _runs_lock:
        run = RUNS.get(run_id)
        if run is None:
            run = RUNS[run_id] = Run(run_id=run_id)
        return run


def register_run(payload: dict) -> Run:
    """Register a benchmark run. root is relative to the server workspace and must live under runs/."""
    run_id = str(payload.get("run_id") or "").strip()
    if not run_id or run_id == "-":
        raise ToolError("INVALID_ARGS", "run_id is required")
    root = (config.WORKSPACE / str(payload.get("root") or f"{RUNS_SUBDIR}/{run_id}")).resolve()
    if (config.WORKSPACE / RUNS_SUBDIR).resolve() not in root.parents:
        raise ToolError("INVALID_ARGS", f"run root must be under {RUNS_SUBDIR}/")
    remote_env = bool(payload.get("exec_url"))
    if remote_env:
        root.mkdir(parents=True, exist_ok=True)   # local mirror only; the run's files live in its task container
    if not root.is_dir():
        raise ToolError("FILE_NOT_FOUND", f"run root does not exist: {root}")
    max_steps = payload.get("max_steps")
    allowed = payload.get("allowed_tools")
    if allowed is not None and (not isinstance(allowed, list) or not all(isinstance(x, str) for x in allowed)
                                or not set(allowed).issubset(TOOLS)):
        raise ToolError("INVALID_ARGS", "allowed_tools must be a list of registered tool names")
    run = Run(run_id=run_id, root=root, exec_url=payload.get("exec_url") or None,
              exec_token=payload.get("exec_token") or None,
              max_steps=int(max_steps) if max_steps else None,
              answer_schema=payload.get("answer_schema") or None, registered=True,
              allowed_tools=frozenset(allowed) if allowed is not None else None)
    with _runs_lock:
        RUNS[run_id] = run
    info = {k: v for k, v in payload.items() if k != "exec_token"}
    log_dir = run_log_dir(run_id)
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "run.json").write_text(json.dumps(info, ensure_ascii=False, indent=2))
    (log_dir / "steps.jsonl").write_text("")
    if remote_env:
        shutil.rmtree(log_dir / "snapshots", ignore_errors=True)       # steps pulled from the container go here
        (log_dir / "snapshot_pull.jsonl").unlink(missing_ok=True)
        remote.call(run, "/configure", {"roots": payload.get("track_roots"), "probes": payload.get("probes") or {}})
        snapshots.pull(run, 0)   # the initial state must not stay readable in the container (see core/snapshots.py)
    else:
        snapshots.start(run)
    return run


def close_run(run_id: str, *, timeout_s: float = 30.0) -> dict:
    """Stop admission and wait for existing calls, their snapshots and logs to finish."""
    run = get_run(run_id)
    with run.condition:
        run.closing = True
        run.finished = run.finished or "closed"
        run.condition.notify_all()
        idle = run.condition.wait_for(lambda: run.in_flight == 0, timeout=max(0.0, min(timeout_s, 30.0)))
        state = run.public()
        if not idle or run.dispatch_errors:
            state["settled"] = False
            state["close_error"] = "in_flight_timeout" if not idle else "dispatch_failed"
            return state
    if run.root and run.exec_url:   # remote mode: drop the local mirror, the container holds the state
        shutil.rmtree(run.root, ignore_errors=True)
    elif run.root and os.geteuid() == 0:
        for dirpath, dirnames, filenames in os.walk(run.root):
            for name in [*dirnames, *filenames]:
                try:
                    os.chown(os.path.join(dirpath, name), workspace.TASK_UID, workspace.TASK_UID, follow_symlinks=False)
                except OSError:
                    pass
    return run.public()


def new_exec_token() -> str:
    return secrets.token_hex(16)


def _begin(run: Run) -> int:
    with run.lock:
        if run.finished == "submitted":
            raise ToolError("RUN_FINISHED", "the answer was already submitted; the run is over, stop calling tools")
        if run.finished:
            raise ToolError("BUDGET_EXCEEDED" if run.finished == "budget" else "RUN_FINISHED",
                            f"the run is over ({run.finished})")
        if run.max_steps and run.step >= run.max_steps:
            run.finished = "budget"
            raise ToolError("BUDGET_EXCEEDED", f"the budget of {run.max_steps} tool calls is used up; the run is over")
        run.step += 1
        return run.step


def _container_types(annotation) -> tuple:
    """(list/tuple/dict) types a parameter annotation accepts, looking through Annotated / Optional."""
    origin = typing.get_origin(annotation)
    if origin is typing.Annotated:
        return _container_types(typing.get_args(annotation)[0])
    if origin in (typing.Union, types.UnionType):
        out = ()
        for arg in typing.get_args(annotation):
            out += _container_types(arg)
        return out
    base = origin or annotation
    return (base,) if base in (list, tuple, dict) else ()


def coerce_json_args(name: str, args: dict) -> tuple[dict, list[str]]:
    """Some providers send optional array/object arguments as JSON strings ("[0, 0, 880, 700]"). Decode them when the
    parameter only takes arrays/objects and the string decodes to exactly that kind; everything else is untouched."""
    spec = TOOLS.get(name)
    if spec is None:
        return args, []
    try:
        hints = typing.get_type_hints(spec.fn, include_extras=True)
    except Exception:  # noqa: BLE001
        return args, []
    out, coerced = dict(args), []
    for key, value in args.items():
        kinds = _container_types(hints.get(key))
        if not kinds or not isinstance(value, str) or str in kinds:
            continue
        try:
            decoded = json.loads(value)
        except ValueError:
            continue
        if (isinstance(decoded, list) and (list in kinds or tuple in kinds)) or (isinstance(decoded, dict) and dict in kinds):
            out[key] = decoded
            coerced.append(key)
    return out, coerced


_MISLABELED = ("PackageNotFoundError", "BadZipFile", "not a zip file", "file is not a database",
               "cannot identify image file")


def _run_tool(name: str, args: dict) -> ToolResult:
    spec = TOOLS.get(name)
    if spec is None:
        raise ToolError("UNKNOWN_TOOL", f"no tool named {name}")
    try:
        output = validate_call(spec.fn)(**args)
    except ValidationError as exc:
        raise ToolError("INVALID_ARGS", "; ".join(
            f"{'.'.join(str(p) for p in e['loc']) or 'args'}: {e['msg']}" for e in exc.errors(include_url=False)))
    except ToolError:
        raise
    except Exception as exc:  # noqa: BLE001 - unexpected failures become TOOL_FAILED without a stack trace
        detail = f"{type(exc).__name__}: {str(exc)[:300]}"
        if any(m in detail for m in _MISLABELED):   # the file's content does not match its extension: not the env
            raise ToolError("UNSUPPORTED_FORMAT", f"the file's content does not match its type ({detail[:200]})")
        raise ToolError("TOOL_FAILED", detail)
    return output if isinstance(output, ToolResult) else ToolResult(data=output)


def _cap(text: str, step: int, keep_tail: bool) -> tuple[str, str | None]:
    """opencode-style truncation: keep MAX_LINES / MAX_BYTES and save the full text to a file."""
    lines = text.split("\n")
    if len(lines) <= MAX_LINES and len(text.encode("utf-8")) <= MAX_BYTES:
        return text, None
    kept, size = [], 0
    for line in (reversed(lines) if keep_tail else lines):
        cost = len(line.encode("utf-8")) + (1 if kept else 0)
        if len(kept) >= MAX_LINES or size + cost > MAX_BYTES:
            break
        kept.append(line)
        size += cost
    if keep_tail:
        kept.reverse()
    full = workspace.current_root() / config.OUTPUT_SUBDIR / "outputs" / f"step_{step}.txt"
    workspace.make_parents(full)
    full.write_text(text, encoding="utf-8")
    workspace.give_to_task_user(full)
    shown = f"{workspace.VIRTUAL_ROOT}/{workspace.relative(full)}" if current_run.get() and current_run.get().root \
        else workspace.relative(full)
    hint = (f"(Output truncated: showing {len(kept)} of {len(lines)} lines. Full output saved to {shown}; "
            f"use grep to search it or read with offset/limit.)")
    preview = "\n".join(kept)
    return (f"{hint}\n\n{preview}" if keep_tail else f"{preview}\n\n{hint}"), shown


@dataclass
class Outcome:
    step: int | None
    ok: bool
    text: str
    images: list[tuple[bytes, str]]
    error: ToolError | None = None


def dispatch(name: str, raw_args: dict | None) -> Outcome:
    """Run one tool call under the protocol. Never raises: failures come back as an error Outcome."""
    run = get_run(run_id_var.get()) if config.ALLOW_LOCAL else RUNS.get(run_id_var.get())
    if run is None or not run.registered and not config.ALLOW_LOCAL:
        exc = ToolError("PROTOCOL_ERROR", "no run: start a run first (X-TEB-Run-Id must name a registered run)")
        return Outcome(step=None, ok=False, text=str(exc), images=[], error=exc)
    with run.condition:
        if run.closing:
            # Do not append late rejections to the per-run log after close acknowledged it.
            # The harness session still records the rejected model-visible call.
            exc = ToolError("RUN_FINISHED", "the run is closing or closed; stop calling tools")
            return Outcome(step=None, ok=False, text=str(exc), images=[], error=exc)
        run.in_flight += 1
    failed = False
    try:
        return _dispatch_active(run, name, raw_args)
    except BaseException:
        failed = True
        raise
    finally:
        with run.condition:
            run.dispatch_errors += int(failed)
            run.in_flight -= 1
            run.condition.notify_all()


def _dispatch_active(run: Run, name: str, raw_args: dict | None) -> Outcome:
    """One admitted call; admission accounting surrounds all snapshot and log writes."""
    started = time.perf_counter()
    args = dict(raw_args or {})
    record = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "run_id": run.run_id,
              "channel": channel_var.get(), "tool": name, "args": args}
    try:
        step = _begin(run)
    except ToolError as exc:
        record.update(step=None, ok=False, error_code=exc.code, error_message=exc.message, blame=exc.blame,
                      latency_ms=0.0)
        log_step(record)
        return Outcome(step=None, ok=False, text=str(exc), images=[], error=exc)

    root_token = workspace.root_var.set(run.root)
    remote_token = workspace.remote_var.set(run if run.exec_url and run.registered else None)
    run_token = current_run.set(run)
    images: list[tuple[bytes, str]] = []
    try:
        if run.allowed_tools is not None and name not in run.allowed_tools:
            raise ToolError("PERMISSION_DENIED", f"tool {name} is unavailable under this run's protocol")
        call_args, coerced = coerce_json_args(name, args)
        if coerced:
            record["coerced_args"] = coerced
        result = _run_tool(name, call_args)
        if result.text is not None:
            body = result.text
        else:
            data = json.loads(json.dumps(result.data if result.data is not None else {}, ensure_ascii=False,
                                         default=str))
            meta = []
            for returned in result.images:
                png, mime, info = encode_for_model(returned.path)
                images.append((png, mime))
                meta.append({"label": returned.label, **info})
            if meta:
                data = {**data, "returned_images": meta}
            body = json.dumps(data, ensure_ascii=False)
        if result.text is not None:
            for returned in result.images:
                png, mime, _ = encode_for_model(returned.path)
                images.append((png, mime))
        shown, saved = (body, None) if result.self_limited else _cap(body, step, result.keep_tail)
        if workspace.remote_var.get() is not None:
            workspace.sync_uploads(run)   # files the tool wrote go into the task container
        record.update(ok=True, output=body[:MAX_LOGGED_OUTPUT_CHARS], output_chars=len(body), truncated_to=saved,
                      images=[str(r.path) for r in result.images])
        outcome = Outcome(step=step, ok=True, text=f"[step {step}]\n{shown}", images=images)
    except ToolError as exc:
        record.update(ok=False, error_code=exc.code, error_message=exc.message, blame=exc.blame)
        outcome = Outcome(step=step, ok=False, text=f"[step {step}]\n{exc}", images=[], error=exc)
    finally:
        try:
            snapshots.after_step(run, step)
        finally:
            workspace.remote_var.reset(remote_token)
            workspace.root_var.reset(root_token)
            current_run.reset(run_token)
    record.update(step=step, latency_ms=round((time.perf_counter() - started) * 1000, 2))
    log_step(record)
    return outcome


def finish_run(run: Run, reason: str) -> None:
    with run.lock:
        run.finished = reason
