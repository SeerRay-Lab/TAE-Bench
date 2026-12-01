#!/usr/bin/env python3
"""Parallel launcher for a fixed TAE-Bench suite: many (model x task) runs at once, resumable, with clean shutdown.

    python -B utils/run_parallel.py --config utils/run_parallel.example.yaml --out results/<batch> [--dry-run]
    python -B utils/run_parallel.py --config ... --out ... --mode reference      # environment acceptance, no model

One runner process per attempt (`python -m runner run --task KEY --runs 1 --out <attempt dir>`), so a crash or a kill
costs one attempt, never a batch. Layout: <out>/<model slug>/<group__task>/a<k>/{launcher.json, launcher.log, <run_id>/}.
The run directories are the source of truth: restarting the launcher with the same --out re-classifies every attempt
and schedules only what is missing (see classify_attempt for the outcome classes and which ones are re-run).

What it adds on top of the runner (docs/running_parallel.md has the full rationale):
  * concurrency caps: global (--jobs), per model (each provider route has its own rate limit), per lane (task groups
    that must not run too many at once; a lane can also be limited per tool-server replica, e.g. the ASR task);
  * several tool-server replicas (`TEB_TOOLS_REPLICAS` in .env, see docker-compose.yml): each attempt is pinned to the least
    loaded replica through TEB_TOOLS_URL (runner registration and the opencode MCP URL both read it);
  * per task, the checkpoint image (and, with --image-hook, per-task images kept outside dockerd) is prepared ONCE
    before its first attempt starts, so concurrent attempts never build the same image at the same time;
  * checker serialisation: a thin `docker` shim on PATH holds a host-wide flock around `docker run` of the verifier
    images listed under `checker_serial` (docs/known_issues.md: RLIMIT_NPROC of their sandbox uid is counted host-wide);
  * shutdown/timeout handling that also stops opencode (it runs in its own session) and removes the attempt's
    containers by its run id. It never calls `python -m runner cleanup`, which removes EVERY task container.
"""

import argparse
import fcntl
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from runner.suites import load_suite  # noqa: E402
from runner.taskspec import load_task  # noqa: E402

VERSION = "run_parallel/1"
OPENCODE_ABORT_S = 290          # opencode aborts any MCP tool call after 300 s (observed: 267-300 s after its start)
TRUNCATION_TOKENS = 30000       # opencode caps a reply at 32000 output tokens
EXEC_TOOLS = {"shell", "python", "teb_shell", "teb_python"}
# a tool error the tool server itself returned starts with "[step N]" or carries its "[ERROR_CODE]"
SERVER_ERROR = re.compile(r"\[step \d+\]|\[[A-Z][A-Z_]{2,}\]")  # their duration is chosen by the model (timeout_ms)
CONTEXT_PATTERNS = re.compile(r"context|too long|too many tokens|maximum.*tokens|max(imum)? message tokens|"
                              r"exceed|token limit|prompt is too long|input length", re.I)
TRANSIENT_PATTERNS = re.compile(r"prematurely closed|connection|timed? ?out|reset|upstream|temporar|overload|"
                                r"try again|unavailable|bad gateway|internal error", re.I)
# "limitation" removed - the API gateway answers a plain rate limit with
# {"code": "429", "message": "Too many requests", "type": "limitation"}, which blocked Kimi-K3 on one launcher
QUOTA_PATTERNS = re.compile(r"quota|insufficient balance|billing|arrears|余额|欠费|配额", re.I)
RATE_LIMIT_PATTERNS = re.compile(r"too many requests|rate.?limit|requests per|retry after|slow down", re.I)
DOOM_PATTERNS = re.compile(r"doom_loop|rule which prevents you from using", re.I)
ENV_RETRY_CAP = 2               # env-type outcomes are re-run once; a second hit counts (flagged), the pair is kept

# Outcome classes. counts: a valid model result (enters the report). rerun: environment or transient provider
# failure -> a new attempt (up to --max-attempts). Everything else is final but listed for review.
# env_tool_timeout / env_error are re-run only while attempt < ENV_RETRY_CAP (a slow tool is often task-intrinsic);
# after that the attempt counts with its flag, so the pair never silently leaves the denominator (effective()).
OUTCOMES = {
    "complete":          dict(counts=True,  rerun=False),
    "timeout":           dict(counts=True,  rerun=False),   # task time budget exhausted: a model result
    "truncated_32k":     dict(counts=True,  rerun=False),   # last reply hit opencode's 32k output cap, no submission
    "truncated_other":   dict(counts=True,  rerun=False),   # last reply finish=length below 32k (provider cap), no submission
    "context_overflow":  dict(counts=True,  rerun=False),   # 400 context/too-long: counted as a model failure
    "model_stopped":     dict(counts=True,  rerun=False),   # opencode stopped the model (doom loop) or content filter
    "provider_retryable": dict(counts=False, rerun=True),   # 429 / 5xx / dropped connection after opencode's retries
    "env_tool_timeout":  dict(counts=False, rerun=True),    # a non-exec tool call was aborted (300 s) and run failed
    "env_error":         dict(counts=False, rerun=True),    # tool error blamed on the environment and run failed
    "infra_error":       dict(counts=False, rerun=True),    # runner status error, archive incomplete, harness crash
    "launch_failed":     dict(counts=False, rerun=True),    # no run directory was created
    "stale":             dict(counts=False, rerun=True),    # launcher or runner died mid-run
    "scoring_error":     dict(counts=False, rerun=False),   # the run is fine, only runtime scoring failed: re-score
    "auth_error":        dict(counts=False, rerun=False),   # 401/403: fix the provider config; model is blocked
    "quota_exhausted":   dict(counts=False, rerun=False),   # 429 quota/billing: model is blocked
    "provider_bad_request": dict(counts=False, rerun=False),  # other 4xx: needs a look (often config, not model)
    "replay_fail":       dict(counts=False, rerun=False),   # reference mode: environment acceptance failed
    "running":           dict(counts=False, rerun=False),   # still in progress (its runner process is alive)
}
ENV_CLASSES = ("env_tool_timeout", "env_error")
BLOCKING = ("auth_error", "quota_exhausted")


def effective(outcome: str, attempt: int) -> dict:
    """counts/rerun of an outcome for the attempt number it happened on."""
    info = dict(OUTCOMES.get(outcome, {"counts": False, "rerun": False}))
    if outcome in ENV_CLASSES and attempt >= ENV_RETRY_CAP:
        info.update(counts=True, rerun=False)
    return info


# attempts ended by a launcher stop or an orphan reap are interruptions, not tries: they never use up --max-attempts
KILLED_BY_LAUNCHER = ("launcher stopped", "orphan of an earlier launcher")
# files under <run>/ that opencode rewrites while a run is alive (see Launcher._attempt_active)
OPENCODE_LIVE_FILES = ("harness/data/opencode/opencode.db-wal", "harness/data/opencode/opencode.db",
                       "harness/data/opencode/log/opencode.log")


def _write_json_atomic(path: Path, obj) -> None:
    """Readers on other machines must never see a truncated file (rename is atomic on the shared disk)."""
    tmp = path.with_name(f".{path.name}.{socket.gethostname()}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    os.replace(tmp, path)


def _read_json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _error_tuple(err: dict) -> tuple:
    data = err.get("data") if isinstance(err.get("data"), dict) else {}
    body = data.get("responseBody")
    headers = data.get("responseHeaders") if isinstance(data.get("responseHeaders"), dict) else {}
    upstream = headers.get("x-mife-upstream-status")
    text = " ".join(str(x) for x in (data.get("message"), body, err.get("message")) if x)[:1500]
    status = data.get("statusCode")
    return (err.get("name"), status if isinstance(status, int) else None, text,
            int(upstream) if str(upstream or "").isdigit() else None)


def _session_signals(run_dir: Path) -> dict:
    """Errors (name, status, message+body, gateway upstream status), the LAST assistant reply's finish/tokens and
    tool calls that opencode aborted. Read locally only; launcher files keep the class, never provider text."""
    out = {"errors": [], "last_finish": None, "last_out_tokens": 0, "aborted_tools": []}
    session = _read_json(run_dir / "session.json") or {}
    for msg in session.get("messages") or []:
        info = (msg or {}).get("info") or {}
        if isinstance(info.get("error"), dict):
            out["errors"].append(_error_tuple(info["error"]))
        if info.get("role") == "assistant" and info.get("finish"):
            tok = info.get("tokens") or {}
            out["last_finish"] = info.get("finish")
            out["last_out_tokens"] = int(tok.get("output") or 0) + int(tok.get("reasoning") or 0)
        for part in (msg or {}).get("parts") or []:
            st = part.get("state") or {} if part.get("type") == "tool" else {}
            if st.get("status") == "error" and part.get("tool") not in EXEC_TOOLS:
                raw = str(st.get("error") or "")
                if SERVER_ERROR.search(raw):
                    continue           # the tool server answered (e.g. web_fetch's own 30 s UPSTREAM_TIMEOUT): not an abort
                text = raw.lower()
                t = st.get("time") or {}
                took = ((t.get("end") or 0) - (t.get("start") or 0)) / 1000
                if "timed out" in text or "aborted" in text or took >= 240:
                    out["aborted_tools"].append(part.get("tool"))
    events = run_dir / "events.jsonl"
    if events.exists():
        for line in events.read_text(errors="replace").splitlines():
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            if isinstance(ev, dict) and ev.get("type") == "error" and isinstance(ev.get("error"), dict):
                out["errors"].append(_error_tuple(ev["error"]))
    return out


def _step_signals(run_dir: Path) -> dict:
    """steps.jsonl records are flat: ok, error_code, error_message, blame (model/env/control), latency_ms."""
    slow_tool, slow_exec, env_errors, exec_timeouts, upstream = [], 0, Counter(), 0, 0
    steps = run_dir / "steps.jsonl"
    if steps.exists():
        for line in steps.read_text(errors="replace").splitlines():
            try:
                s = json.loads(line)
            except ValueError:
                continue
            if not isinstance(s, dict):
                continue
            if (s.get("latency_ms") or 0) / 1000 >= OPENCODE_ABORT_S:
                if s.get("tool") in EXEC_TOOLS:
                    slow_exec += 1
                else:
                    slow_tool.append(s.get("tool"))
            code, blame = s.get("error_code"), s.get("blame")
            if code == "EXEC_TIMEOUT":
                exec_timeouts += 1
            elif code in ("UPSTREAM_ERROR", "UPSTREAM_TIMEOUT"):
                upstream += 1
            elif blame == "env" and code:
                env_errors[code] += 1
    return {"slow_tool_calls": slow_tool, "slow_exec_calls": slow_exec, "env_error_codes": dict(env_errors),
            "exec_timeouts": exec_timeouts, "upstream_errors": upstream}


def classify_run(run_dir: Path, mode: str = "model") -> dict:
    """Outcome of one finished run directory (see OUTCOMES). Order matters: a run that submitted and was scored is a
    model result whatever happened after the submission; environment flags only re-run runs that did not succeed."""
    run = _read_json(run_dir / "run.json")
    ev = _read_json(run_dir / "evaluation.json") or {}
    if not run:
        return {"run_id": run_dir.name, "outcome": "infra_error", "detail": "run.json missing or unreadable"}
    res = {"run_id": run.get("run_id") or run_dir.name, "status": run.get("status"), "end_reason": run.get("end_reason"),
           "success": ev.get("success"), "score": ev.get("score"), "checker_score": ev.get("checker_score"),
           "submitted": ev.get("submitted")}
    if mode == "reference":
        rep = _read_json(run_dir / "replay.json") or {}
        res.update(ok=rep.get("ok"), max_call_seconds=rep.get("max_call_seconds"))
        if run.get("status") in ("initializing", "running", "evaluating"):
            return {**res, "outcome": "stale"}
        if rep.get("ok") is True:
            return {**res, "outcome": "complete"}
        if run.get("status") == "error" or rep.get("error"):
            return {**res, "outcome": "env_error", "detail": rep.get("error") or run.get("error")}
        return {**res, "outcome": "replay_fail", "detail": {k: rep.get(k) for k in
                ("failures", "must_not_effective", "slow_calls", "checker_score", "success")}}

    status, end = run.get("status"), run.get("end_reason")
    ses, stp = _session_signals(run_dir), _step_signals(run_dir)
    res.update({k: v for k, v in stp.items() if v})
    if ses["aborted_tools"]:
        res["aborted_tools"] = ses["aborted_tools"]
    if status in ("initializing", "running", "evaluating"):
        return {**res, "outcome": "stale"}
    errors = ses["errors"]
    codes = {c for _, c, _, _ in errors if c}
    names = {n for n, _, _, _ in errors}
    scored = ev.get("scoring_status") == "complete" and ev.get("success") is not None
    if "ProviderAuthError" in names or codes & {401, 403}:
        return {**res, "outcome": "auth_error"}
    if any(c == 429 and QUOTA_PATTERNS.search(t) and not RATE_LIMIT_PATTERNS.search(t) for _, c, t, _ in errors):
        return {**res, "outcome": "quota_exhausted"}
    if status == "complete" and not ev:
        return {**res, "outcome": "scoring_error", "detail": "status complete but no evaluation.json"}
    if status == "error" and run.get("error_stage") == "scoring" and not run.get("infrastructure_error"):
        return {**res, "outcome": "scoring_error", "detail": str(run.get("error"))[:200]}
    if scored and ev.get("submitted"):
        flags = [k for k in ("aborted_tools", "slow_tool_calls", "env_error_codes") if res.get(k)]
        if end in ("provider_error", "harness_error") or flags:
            res["note"] = "error or environment flag after/around a scored submission: " + ",".join(flags or [end])
        return {**res, "outcome": "complete"}
    if end == "provider_error" or "APIError" in names or "ContextOverflowError" in names:
        if "ContextOverflowError" in names or any(c in (400, 413) and CONTEXT_PATTERNS.search(t)
                                                  and not TRANSIENT_PATTERNS.search(t) for _, c, t, _ in errors):
            return {**res, "outcome": "context_overflow"}
        transient = any((c in (408, 409, 425, 429) or (c or 0) >= 500 or (u or 0) >= 500
                         or (c == 400 and TRANSIENT_PATTERNS.search(t))) for _, c, t, u in errors)
        if transient or (not codes and end == "provider_error"):
            return {**res, "outcome": "provider_retryable", "status_codes": sorted(codes)}
        if any(400 <= c < 500 for c in codes):
            return {**res, "outcome": "provider_bad_request", "status_codes": sorted(codes)}
    if end == "harness_error" and scored and (
            "ContentFilterError" in names or any(n == "UnknownError" and DOOM_PATTERNS.search(t)
                                                 for n, _, t, _ in errors)):
        return {**res, "outcome": "model_stopped"}
    if status == "error" or run.get("infrastructure_error") or end in ("infrastructure_error", "harness_error",
                                                                        "session_export_error"):
        return {**res, "outcome": "infra_error", "detail": run.get("error") or end}
    if not scored:
        return {**res, "outcome": "scoring_error", "detail": f"scoring_status={ev.get('scoring_status')}"}
    if ev.get("success") is not True:       # environment trouble only matters when the run did not succeed
        if stp["env_error_codes"]:
            return {**res, "outcome": "env_error"}
        if ses["aborted_tools"] or stp["slow_tool_calls"]:
            return {**res, "outcome": "env_tool_timeout"}
    if end == "timeout":
        return {**res, "outcome": "timeout"}
    if not ev.get("submitted"):
        if "ContentFilterError" in names:
            return {**res, "outcome": "model_stopped"}
        if ses["last_finish"] == "length" or "MessageOutputLengthError" in names:
            big = ses["last_out_tokens"] >= TRUNCATION_TOKENS or "MessageOutputLengthError" in names
            return {**res, "outcome": "truncated_32k" if big else "truncated_other"}
    return {**res, "outcome": "complete"}


def classify_attempt(adir: Path, mode: str = "model") -> dict:
    launch = _read_json(adir / "launcher.json") or {}
    runs = sorted((p for p in adir.iterdir() if p.is_dir() and (p / "run.json").exists()),
                  key=lambda p: p.stat().st_mtime) if adir.is_dir() else []
    if not runs:
        if not launch.get("ended"):
            if launch.get("host") == socket.gethostname() and _pid_alive(launch.get("pid")):
                return {"outcome": "running", "detail": "starting"}
            return {"outcome": "stale", "detail": "no run directory, launcher record not closed"}
        return {"outcome": "launch_failed", "detail": launch.get("exit_code")}
    res = classify_run(runs[-1], mode)
    if res["outcome"] == "stale" and not launch.get("ended") and launch.get("host") == socket.gethostname() \
            and _pid_alive(launch.get("pid")):
        res["outcome"] = "running"
    if res["outcome"] == "stale" and launch.get("ended") and launch.get("killed"):
        res["detail"] = f"killed by launcher: {launch.get('killed')}"
    res["run_dir"] = str(runs[-1])
    return res


def slug(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model).strip("_")


def task_dirname(key: str) -> str:
    return key.replace("/", "__")


# --------------------------------------------------------------------------------------------- process utilities
def _pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _opencode_pgids(adir: Path) -> set[int]:
    """Process groups of opencode processes that belong to this attempt: the runner starts opencode in a new session
    with OPENCODE_CONFIG=<attempt>/<run_id>/harness/opencode.json, so a signal to the runner never reaches it."""
    prefix, found = str(adir.resolve()) + "/", set()
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            env = (proc / "environ").read_bytes().split(b"\0")
        except OSError:
            continue
        for item in env:
            if item.startswith(b"OPENCODE_CONFIG=") and item[16:].decode(errors="replace").startswith(prefix):
                try:
                    found.add(os.getpgid(int(proc.name)))
                except ProcessLookupError:
                    pass
                break
    return found


def _killpg(pgid: int, sig: int) -> None:
    try:
        os.killpg(pgid, sig)
    except (ProcessLookupError, PermissionError):
        pass


def _run_ids(adir: Path) -> list[str]:
    ids = []
    for p in adir.iterdir() if adir.is_dir() else []:
        meta = _read_json(p / "run.json") if p.is_dir() else None
        if meta and meta.get("run_id"):
            ids.append(meta["run_id"])
    return ids


def remove_attempt_containers(adir: Path, tools_url: str | None) -> list[str]:
    """Remove containers labelled teb.run=<run id of THIS attempt> (never anyone else's) and close the run on the
    tool server (best effort; a closed or unknown run is fine)."""
    removed = []
    for run_id in _run_ids(adir):
        names = subprocess.run(["docker", "ps", "-aq", "--filter", f"label=teb.run={run_id}"],
                               capture_output=True, text=True).stdout.split()
        for cid in names:
            subprocess.run(["docker", "rm", "-f", cid], capture_output=True)
            removed.append(cid)
        if tools_url:
            try:
                req = urllib.request.Request(f"{tools_url}/v1/runs/{run_id}/close", data=b"{}",
                                             headers={"Content-Type": "application/json"})
                urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=5).read()
            except Exception:  # noqa: BLE001
                pass
    return removed


# --------------------------------------------------------------------------------------------- configuration
@dataclass
class Lane:
    name: str
    tasks: set
    capacity: int | None = None
    per_replica: int | None = None


@dataclass
class ModelCfg:
    model: str
    concurrency: int                   # per machine
    cooldown_until: float = 0.0
    blocked: str | None = None
    global_cap: int | None = None      # pool: all machines together (config `global_concurrency`)
    priority: int = 0                  # higher starts first when this machine's slots are scarce (config `priority`)


@dataclass
class TaskInfo:
    key: str
    max_minutes: float
    hook: bool              # has per-task images handled by --image-hook (env image or verifier)
    lane: str | None = None


@dataclass
class Job:
    model: str
    key: str
    attempt: int
    adir: Path
    proc: subprocess.Popen | None = None
    started: float = 0.0
    deadline: float = 0.0
    replica: str | None = None
    log: object = None
    killed: str | None = None
    tries: int = 0          # counted tries incl. this one (0: same as attempt); see KILLED_BY_LAUNCHER
    held_since: float = 0.0  # pool: when this launcher claimed the pair for this job (idle claims are given back)


def _global_cap(m: dict) -> int | None:
    v = m.get("global_concurrency")
    return None if v is None else int(v)


def load_config(path: Path, suite_override: str | None) -> dict:
    cfg = yaml.safe_load(path.read_text()) or {}
    cfg["suite"] = suite_override or cfg.get("suite")
    if not cfg.get("suite"):
        raise SystemExit("config needs `suite:` (or pass --suite)")
    lanes_file = cfg.get("lanes_file")
    if lanes_file:
        # relative to the config file, else to the repository root, else to utils/ (a config copied anywhere works)
        rel = Path(lanes_file)
        candidates = [rel] if rel.is_absolute() else [path.parent / rel, REPO / rel, REPO / "utils" / rel.name]
        lf = next((c for c in candidates if c.is_file()), None)
        if lf is None:
            raise SystemExit(f"lanes_file {lanes_file!r} not found; looked in: " + ", ".join(str(c) for c in candidates))
        extra = yaml.safe_load(lf.read_text()) or {}
        extra = extra.get(cfg["suite"], extra)
        cfg.setdefault("lanes", {}).update({k: v for k, v in (extra.get("lanes") or {}).items()
                                            if k not in (cfg.get("lanes") or {})})
        cfg.setdefault("checker_serial", extra.get("checker_serial") or [])
    return cfg


def discover_replicas(spec) -> list[str]:
    if spec and spec != "auto":
        urls = spec if isinstance(spec, list) else [u.strip() for u in str(spec).split(",") if u.strip()]
    else:
        project = os.environ.get("COMPOSE_PROJECT_NAME") or "teb"     # only this checkout's stack (runner loads .env)
        out = subprocess.run(["docker", "ps", "--filter", "label=com.docker.compose.service=teb-tools",
                              "--filter", f"label=com.docker.compose.project={project}",
                              "--format", "{{.Ports}}"], capture_output=True, text=True).stdout
        ports = sorted({int(m) for m in re.findall(r"127\.0\.0\.1:(\d+)->8080/tcp", out)})
        urls = [f"http://127.0.0.1:{p}" for p in ports] or [os.environ.get("TEB_TOOLS_URL", "http://127.0.0.1:8765")]
    healthy = []
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for url in urls:
        try:
            health = json.loads(opener.open(f"{url}/health", timeout=10).read())
            if health.get("ok", True):
                healthy.append(url)
        except Exception as exc:  # noqa: BLE001
            print(f"[launcher] tool server {url} unhealthy: {type(exc).__name__}", file=sys.stderr)
    if not healthy:
        raise SystemExit(f"no healthy tool server among {urls}")
    return healthy


SHIM = r"""#!/bin/sh
# docker shim installed by utils/run_parallel.py. `docker run` of the images matched by TEB_DOCKER_SERIAL_RE waits for
# a host-wide lock (docs/known_issues.md); every other docker command goes straight to the real binary.
if [ "$1" = run ] && [ -n "$TEB_DOCKER_SERIAL_RE" ] && printf '%s\n' "$*" | grep -Eq -- "$TEB_DOCKER_SERIAL_RE"; then
  exec flock "$TEB_DOCKER_LOCK" "$TEB_REAL_DOCKER" "$@"
fi
exec "$TEB_REAL_DOCKER" "$@"
"""


def checker_serial_regex(keys: list[str]) -> str:
    """Image-tag regex of the verifier images of `keys` (tag = teb-tbv-<verifier slug with - for _>:<digest>)."""
    parts = []
    for key in keys:
        task = load_task(key)
        answer = _read_json(task.gold_answer_path) or {}
        slug_ = (answer.get("verifier") or {}).get("slug") or task.task_id
        parts.append(re.escape(f"teb-tbv-{slug_.replace('_', '-')}:"))
    return "(" + "|".join(parts) + ")" if parts else ""


# --------------------------------------------------------------------------------------------- launcher
class Launcher:
    def __init__(self, args, cfg: dict):
        self.args, self.cfg = args, cfg
        self.mode = args.mode
        self.out = args.out.resolve()
        self.stop = threading.Event()
        self.lock = threading.RLock()
        self.stop_signal = None
        self.shim_dir = None
        self.threads: list[threading.Thread] = []
        self.health: dict[str, float] = {}
        self.events = None
        keys = [t["key"] for t in load_suite(cfg["suite"])]
        if args.tasks:
            want = [k.strip() for k in args.tasks.split(",") if k.strip()]
            unknown = sorted(set(want) - set(keys))
            if unknown:
                raise SystemExit(f"not in suite {cfg['suite']}: {unknown}")
            keys = [k for k in keys if k in want]
        self.keys = keys
        models = cfg.get("models") or []
        if self.mode == "reference":
            models = [{"model": "reference-replay", "concurrency": args.jobs}]
        if args.models:
            sel = {m.strip() for m in args.models.split(",")}
            models = [m for m in models if m["model"] in sel]
        self.models = {m["model"]: ModelCfg(m["model"], int(m.get("concurrency") or 1),
                                            global_cap=_global_cap(m), priority=int(m.get("priority") or 0))
                       for m in models}
        if not self.models:
            raise SystemExit("no models selected")
        self.lanes = {}
        for name, spec in (cfg.get("lanes") or {}).items():
            tasks = set(spec.get("tasks") or [])
            missing = tasks - set(t["key"] for t in load_suite(cfg["suite"]))
            if missing:
                raise SystemExit(f"lane {name}: tasks not in suite: {sorted(missing)}")
            self.lanes[name] = Lane(name, tasks, spec.get("capacity"), spec.get("per_replica"))
        self.tasks = {}
        for key in self.keys:
            t = load_task(key)
            hook = bool(t.meta.get("env_dockerfile")) or (t.gold_dir / "verifier").is_dir()
            lane = next((l.name for l in self.lanes.values() if key in l.tasks), None)
            self.tasks[key] = TaskInfo(key, float(t.max_minutes or 60), hook, lane)
        self.checker_serial = list(cfg.get("checker_serial") or [])
        self.replicas = [] if args.dry_run else discover_replicas(args.tools or cfg.get("tools"))
        self.pending: list[Job] = []
        self.running: list[Job] = []
        self.done: dict[tuple, dict] = {}
        self.prepared: set = set()
        self.preparing: set = set()
        self.prep_failed: dict = {}
        self.hook_loaded: set = set()
        self.releasing: set = set()
        # pool mode (--pool): several machines share one --out; every (model, task) pair is claimed atomically on the
        # shared disk before its first attempt, so no pair runs twice and machines can join or leave at any time
        self.pool = bool(getattr(args, "pool", False))
        self.host = getattr(args, "pool_id", None) or socket.gethostname()
        self.deferred: list[Job] = []          # pairs another live machine holds: re-checked every --pool-recheck s
        self.claimed: set = set()              # (model, key) pairs this launcher holds
        self.lost: set = set()                 # pairs whose claim another machine took while this one still ran them
        self.foreign_running: Counter = Counter()   # model -> attempts other live machines run (their status files)
        self.next_global = 0.0
        self.next_recheck = 0.0
        if self.pool and args.only_failed:
            raise SystemExit("--only-failed is not supported with --pool (move the attempts to re-run aside instead)")

    # ---------------------------------------------------------------- bookkeeping
    def log(self, kind: str, **kw) -> None:
        rec = {"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "kind": kind, **kw}
        line = json.dumps(rec, ensure_ascii=False, default=str)
        with self.lock:
            if self.events:
                self.events.write(line + "\n")
                self.events.flush()
        if kind not in ("start",) or self.args.verbose:
            print(f"[launcher] {kind} " + " ".join(f"{k}={v}" for k, v in kw.items() if k not in ("detail",)),
                  flush=True)

    def attempts(self, model: str, key: str) -> list[Path]:
        base = self.out / slug(model) / task_dirname(key)
        if not base.is_dir():
            return []
        return sorted((p for p in base.iterdir() if p.is_dir() and re.fullmatch(r"a\d+", p.name)),
                      key=lambda p: int(p.name[1:]))

    # ---------------------------------------------------------------- pool claims
    def claim_path(self, model: str, key: str) -> Path:
        return self.out / slug(model) / task_dirname(key) / ".claim"

    @staticmethod
    def _read_claim(p: Path):
        """('missing' | 'ok' | 'unreadable', info, age in s). Age comes from stat, independent of the content."""
        try:
            age = time.time() - p.stat().st_mtime
        except FileNotFoundError:
            return "missing", None, 0.0
        except OSError:
            return "unreadable", None, 0.0
        try:
            info = json.loads(p.read_text())
            if not isinstance(info, dict):
                raise ValueError("claim is not an object")
            return "ok", info, age
        except FileNotFoundError:
            return "missing", None, 0.0
        except (OSError, ValueError):
            return "unreadable", None, age

    def _claim_state(self, model: str, key: str) -> str:
        """'mine' | 'fresh' (another live launcher) | 'stale' (owner silent > --claim-stale-minutes) | 'none'."""
        kind, info, age = self._read_claim(self.claim_path(model, key))
        if kind == "missing":
            return "none"
        if kind == "ok" and info.get("host") == self.host:
            # the per-host flock admits one launcher per identity: an older pid of this identity is gone
            return "mine" if info.get("pid") == os.getpid() else "stale"
        # unreadable: a read error (age 0 -> fresh) or an owner that died between create and write (ages -> stale)
        return "stale" if age > self.args.claim_stale_minutes * 60 else "fresh"

    def _create_claim(self, p: Path) -> bool:
        """Create the claim atomically and complete: written under a private name, then hard-linked (EEXIST if
        any claim exists), so no reader ever sees a half-written claim."""
        tmp = p.with_name(f".claim.new.{self.host}.{os.getpid()}.{threading.get_ident()}")
        tmp.write_text(json.dumps({"host": self.host, "pid": os.getpid(), "since": time.time()}))
        try:
            os.link(tmp, p)
            return True
        except FileExistsError:
            return False
        finally:
            tmp.unlink(missing_ok=True)

    def _own(self, model: str, key: str) -> None:
        self.claimed.add((model, key))
        self.lost.discard((model, key))        # a fresh claim supersedes an older loss of the same pair

    def try_claim(self, model: str, key: str) -> bool:
        if (model, key) in self.claimed:
            return True
        p = self.claim_path(model, key)
        p.parent.mkdir(parents=True, exist_ok=True)
        if self._create_claim(p):
            self._own(model, key)
            return True
        state = self._claim_state(model, key)
        if state == "mine":
            self._own(model, key); return True
        if state != "stale":
            return False
        # take over a stale claim under a per-pair lock: re-check, move it aside and create ours as one critical
        # section, so two machines can never both win the same stale claim
        lock = p.with_name(".claim.takeover")
        try:
            os.mkdir(lock)
        except FileExistsError:
            try:     # its holder died inside this millisecond-long section
                if time.time() - lock.stat().st_mtime > 300:
                    os.rmdir(lock)
            except OSError:
                pass
            return False
        try:
            if self._claim_state(model, key) != "stale":
                return False
            try:
                old = p.read_text()[:200]
            except OSError:
                old = "?"
            os.rename(p, p.with_name(f".claim.stale.{self.host}.{os.getpid()}.{int(time.time())}"))
            if not self._create_claim(p):
                return False
            self._own(model, key)
            self.log("claim_taken_over", model=model, task=key, previous=old)
            return True
        except OSError:
            return False
        finally:
            try:
                os.rmdir(lock)
            except OSError:
                pass

    def release_claim(self, model: str, key: str) -> None:
        """Never raises: a claim that cannot be removed simply expires after --claim-stale-minutes."""
        if (model, key) not in self.claimed:
            return
        self.claimed.discard((model, key))
        p = self.claim_path(model, key)
        for _ in range(3):
            kind, info, _ = self._read_claim(p)
            if kind == "missing":
                return
            if kind == "ok":
                if info.get("host") == self.host and info.get("pid") == os.getpid():
                    try:
                        p.unlink()
                    except FileNotFoundError:
                        pass
                    except OSError as exc:
                        self.log("claim_release_failed", model=model, task=key, error=str(exc)[:200])
                return
            time.sleep(0.2)
        self.log("claim_release_unreadable", model=model, task=key)

    def _claim_heartbeat(self) -> None:
        while not self.stop.is_set():
            for model, key in list(self.claimed):
                try:
                    self._beat(model, key)
                except Exception as exc:  # noqa: BLE001  one pair's error never skips the heartbeat of the others
                    try:
                        self.log("heartbeat_error", model=model, task=key, error=f"{type(exc).__name__}: {exc}"[:300])
                    except Exception:  # noqa: BLE001
                        pass
            self.stop.wait(60)

    def _beat(self, model: str, key: str) -> None:
        p = self.claim_path(model, key)
        if not p.parent.is_dir():
            with self.lock:                        # moved away by hand: nothing left to protect
                self.claimed.discard((model, key))
                self.log("claim_lost", model=model, task=key, why="pair directory vanished")
            return
        kind, info, _ = self._read_claim(p)
        if kind == "ok" and not (info.get("host") == self.host and info.get("pid") == os.getpid()):
            with self.lock:                        # clear evidence only: another launcher owns it now
                if (model, key) in self.claimed:
                    self.claimed.discard((model, key)); self.lost.add((model, key))
                    self.log("claim_lost", model=model, task=key, owner=f"{info.get('host')}:{info.get('pid')}")
            return
        if kind == "missing":
            with self.lock:                        # removed by hand or by a reaper: still ours, recreate it
                if (model, key) in self.claimed and self._create_claim(p):
                    self.log("claim_recreated", model=model, task=key)
            return
        try:                                       # 'unreadable' = a read error: keep it, touch it, look again
            os.utime(p)
        except OSError as exc:
            self.log("claim_touch_failed", model=model, task=key, error=str(exc)[:200])

    def _attempt_active(self, adir: Path) -> bool:
        """Did anything in this attempt (launcher.log, run dir, events/steps/session, snapshots) change within
        --orphan-silence-minutes? Its runner and opencode may outlive a launcher that was killed, and keep calling
        the API: never start a second copy of a pair while its previous attempt still writes."""
        def mtime(path) -> float:
            try:
                return os.stat(path, follow_symlinks=False).st_mtime
            except OSError:                        # an entry that vanished during the scan (temp files): skip it
                return 0.0
        try:
            newest = adir.stat().st_mtime
            entries = list(os.scandir(adir))
        except FileNotFoundError:
            return False
        except OSError:
            return True                            # cannot tell: assume it is alive (the deadline still bounds it)
        for e in entries:
            newest = max(newest, mtime(e.path))
            if e.is_dir(follow_symlinks=False):
                try:
                    subs = list(os.scandir(e.path))
                except OSError:
                    subs = []
                for f in subs:
                    newest = max(newest, mtime(f.path))
                for rel in OPENCODE_LIVE_FILES:    # opencode's db and log (not written during one long reply!)
                    newest = max(newest, mtime(os.path.join(e.path, rel)))
        return time.time() - newest < self.args.orphan_silence_minutes * 60

    def _foreign_live(self, adir: Path, launch: dict) -> bool:
        """May another machine's unfinished attempt still be running (and paying)? Until its deadline (start + task
        budget + grace; the runner stops opencode at the task budget) always yes: a live run can write nothing for
        30+ minutes (one long reasoning stream). After the deadline only fresh writes keep it alive."""
        deadline = launch.get("deadline")
        if isinstance(deadline, (int, float)) and time.time() < deadline:
            return True
        return self._attempt_active(adir)

    @staticmethod
    def _next_index(atts: list) -> int:
        return int(atts[-1].name[1:]) + 1 if atts else 1

    @staticmethod
    def _tries(atts: list) -> int:
        """Counted tries: a launcher stop never counts; the first orphan reap of a pair is exempt, later ones count
        (an attempt that keeps taking its machine down must not be re-run forever from machine to machine)."""
        n, orphan_seen = 0, False
        for a in atts:
            killed = str((_read_json(a / "launcher.json") or {}).get("killed") or "")
            if killed.startswith("launcher stopped"):
                continue
            if killed.startswith("orphan") and not orphan_seen:
                orphan_seen = True
                continue
            n += 1
        return n

    def _pair_status(self, model: str, key: str):
        """(done?, next attempt index, counted tries so far, an attempt is still open) from the shared disk."""
        atts = self.attempts(model, key)
        if not atts:
            return False, 1, 0, False
        nxt, tries = self._next_index(atts), self._tries(atts)
        launch = _read_json(atts[-1] / "launcher.json") or {}
        if not launch.get("ended"):
            return False, nxt, tries, True
        last = classify_attempt(atts[-1], self.mode)
        info = effective(last["outcome"], max(tries, 1))
        final = info["counts"] or not info["rerun"] or tries >= self.args.max_attempts
        return final, nxt, tries, False

    def _same_pair_running(self, model: str, key: str) -> bool:
        return any(j.model == model and j.key == key for j in self.running)

    def _pool_admit(self, job: Job) -> str:
        """'go' (claimed; job renumbered from the disk) | 'defer' (someone else has it) | 'drop' (finished)."""
        if self._same_pair_running(job.model, job.key):
            return "defer"
        done, n, tries, open_ = self._pair_status(job.model, job.key)
        if done:
            return "drop"
        if open_:
            last = self.attempts(job.model, job.key)[-1]
            launch = _read_json(last / "launcher.json") or {}
            foreign = launch.get("host") not in (socket.gethostname(), self.host)
            if foreign and (self._claim_state(job.model, job.key) == "fresh" or self._foreign_live(last, launch)):
                return "defer"
        if not self.try_claim(job.model, job.key):
            return "defer"
        try:
            done, n, tries, open_ = self._pair_status(job.model, job.key)   # re-read now that we own it
            if open_:
                last = self.attempts(job.model, job.key)[-1]
                launch = _read_json(last / "launcher.json") or {}
                foreign = launch.get("host") not in (socket.gethostname(), self.host)
                if foreign and self._foreign_live(last, launch):
                    self.release_claim(job.model, job.key)
                    return "defer"
                self._reap_orphan(last, launch)    # its owner is gone: close the dead attempt first
                done, n, tries, _ = self._pair_status(job.model, job.key)
        except BaseException:
            self.release_claim(job.model, job.key)  # never keep a claim whose admission did not finish
            raise
        if done:
            self.release_claim(job.model, job.key)
            return "drop"
        job.attempt, job.adir, job.tries = n, self.out / slug(job.model) / task_dirname(job.key) / f"a{n}", tries + 1
        job.held_since = time.time()
        return "go"

    def _refresh_global(self) -> None:
        """Pool: re-read per-model concurrency / global_concurrency from the config (edit it to throttle a model on
        every machine within a minute, no restart) and count what the other live machines run of each model."""
        try:
            cfg = yaml.safe_load(Path(self.args.config).read_text()) or {}
            for m in cfg.get("models") or []:
                mc = self.models.get(m.get("model"))
                if mc is not None:
                    mc.concurrency, mc.global_cap = int(m.get("concurrency") or 1), _global_cap(m)
                    mc.priority = int(m.get("priority") or 0)
        except Exception as exc:  # noqa: BLE001  keep the previous values
            self.log("config_reload_failed", error=f"{type(exc).__name__}: {exc}"[:300])
        running = Counter()
        for st in self.out.glob("launcher_status.*.json"):
            try:
                if st.name == f"launcher_status.{self.host}.json" or time.time() - st.stat().st_mtime > 120:
                    continue                   # this machine, or a launcher that stopped writing (dead / finished)
                for model, counts in (json.loads(st.read_text()).get("per_model") or {}).items():
                    running[model] += int((counts or {}).get("running") or 0)
            except (OSError, ValueError, TypeError, AttributeError):
                continue
        self.foreign_running = running

    def _recheck_deferred(self) -> None:
        for job in list(self.deferred):
            try:
                if self.models[job.model].blocked:
                    self.deferred.remove(job)
                    self.done[(job.model, job.key)] = {"outcome": "auth_error", "detail": "model blocked"}
                    self.release_claim(job.model, job.key)
                    continue
                state = self._claim_state(job.model, job.key)
                if state == "fresh":
                    continue                       # its owner is alive: look again later (cheap check first)
                if state == "mine":                # left over from an admission that did not finish: give it back
                    self.claimed.add((job.model, job.key))
                    self.release_claim(job.model, job.key)
                done, n, tries, _ = self._pair_status(job.model, job.key)
                self.deferred.remove(job)
                if not done:                       # admission (claim, liveness) is decided again in _schedule
                    self.pending.append(Job(job.model, job.key, n, self.out / slug(job.model) / task_dirname(job.key)
                                            / f"a{n}", tries=tries + 1))
            except Exception as exc:  # noqa: BLE001  a shared-disk hiccup must never stop the launcher
                self.log("pool_error", model=job.model, task=job.key, where="recheck",
                         error=f"{type(exc).__name__}: {exc}"[:300])

    def plan(self) -> None:
        """Classify everything already on disk and queue what is missing."""
        order = sorted(self.keys, key=lambda k: (self.tasks[k].lane is None, -self.tasks[k].max_minutes,
                                                 self.keys.index(k)))
        stats = Counter()
        for key in order:
            for model in self.models:
                atts = self.attempts(model, key)
                busy_elsewhere = False
                for adir in atts:   # adopt leftovers of a dead launcher before deciding anything
                    raw = adir / "launcher.json"
                    launch = _read_json(raw) or {}
                    if not launch.get("ended"):
                        foreign = launch.get("host") not in (socket.gethostname(), self.host)
                        if self.pool and (foreign or (raw.exists() and not launch)) and (
                                self.args.dry_run or self._claim_state(model, key) == "fresh"
                                or self._foreign_live(adir, launch)):
                            busy_elsewhere = True      # another machine's attempt that may still run: never touch it
                            continue
                        if self.args.dry_run:
                            continue                   # a preview never signals or rewrites anything
                        self._reap_orphan(adir, launch)
                    elif not self.args.dry_run and str(launch.get("killed") or "").startswith("orphan") \
                            and launch.get("host") in (socket.gethostname(), self.host):
                        self._kill_local_runner(adir, launch)   # closed by another machine, runner still alive here
                nxt, tries = self._next_index(atts), self._tries(atts)
                if busy_elsewhere:
                    self.deferred.append(Job(model, key, nxt, self.out / slug(model) / task_dirname(key) / f"a{nxt}",
                                             tries=tries + 1))
                    stats["deferred:busy_elsewhere"] += 1
                    continue
                last = classify_attempt(atts[-1], self.mode) if atts else None
                n = max(tries, 1) if atts else 0
                job = Job(model, key, nxt, self.out / slug(model) / task_dirname(key) / f"a{nxt}", tries=tries + 1)
                if last is None:
                    if self.args.only_failed:
                        stats["skipped:not-started"] += 1
                    else:
                        self.pending.append(job); stats["queued"] += 1
                    continue
                info = effective(last["outcome"], n)
                if info["counts"]:
                    self.done[(model, key)] = last; stats["done:" + last["outcome"]] += 1
                elif info["rerun"] and (n < self.args.max_attempts or self.args.only_failed):
                    self.pending.append(job); stats["queued"] += 1
                elif info["rerun"]:
                    self.done[(model, key)] = {**last, "exhausted": True}; stats["exhausted"] += 1
                elif self.args.only_failed and last["outcome"] not in BLOCKING:
                    self.pending.append(job); stats["queued:review"] += 1
                else:
                    self.done[(model, key)] = last; stats["final:" + last["outcome"]] += 1
                if last["outcome"] in BLOCKING and not self.args.only_failed:
                    self.models[model].blocked = last["outcome"]
        self.log("plan", suite=self.cfg["suite"], tasks=len(self.keys), models=len(self.models),
                 replicas=len(self.replicas), **{k.replace(":", "_"): v for k, v in sorted(stats.items())})

    def _kill_local_runner(self, adir: Path, launch: dict) -> None:
        """Stop what an earlier launcher of THIS machine left running for this attempt (opencode, runner)."""
        for pgid in _opencode_pgids(adir):
            _killpg(pgid, signal.SIGTERM)
        pid = launch.get("pid")
        if _pid_alive(pid):
            try:
                if Path(f"/proc/{pid}/cmdline").read_bytes().find(str(adir).encode()) >= 0:
                    _killpg(os.getpgid(pid), signal.SIGINT)
                    time.sleep(5)
                    _killpg(os.getpgid(pid), signal.SIGKILL)
            except (OSError, ProcessLookupError):
                pass

    def _reap_orphan(self, adir: Path, launch: dict) -> None:
        fresh = _read_json(adir / "launcher.json")
        if fresh is not None:
            if fresh.get("ended"):
                return                             # closed meanwhile (its launcher finished it): nothing to do
            launch = fresh
        if launch.get("host") in (socket.gethostname(), self.host):
            self._kill_local_runner(adir, launch)  # process ids recorded by another machine mean nothing here
        removed = remove_attempt_containers(adir, launch.get("replica"))
        launch.update(ended=time.time(), killed="orphan of an earlier launcher", removed_containers=removed)
        try:   # record what the orphan left behind (an orphaned runner may still have completed its run)
            res = classify_attempt(adir, self.mode)
            if res["outcome"] != "stale":          # the runner had finished: a real result, a real try
                launch.update(killed=None, adopted="orphan of an earlier launcher, its run had finished")
            info = effective(res["outcome"], int(launch.get("tries") or launch.get("attempt") or 1))
            launch["outcome"] = {**res, "counts": info["counts"], "rerun": info["rerun"]}
        except Exception:  # noqa: BLE001
            pass
        _write_json_atomic(adir / "launcher.json", launch)
        self.log("orphan", attempt=str(adir.relative_to(self.out)), removed=len(removed))

    # ---------------------------------------------------------------- images
    def _hook(self, action: str, key: str) -> bool:
        if not self.args.image_hook:
            return True
        cmd = shlex.split(self.args.image_hook) + [action, key]
        p = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=3600)
        if p.returncode != 0:
            self.log("hook_failed", action=action, task=key, detail=(p.stderr or p.stdout)[-800:])
        return p.returncode == 0

    def _prepare(self, key: str) -> None:
        ok, detail = True, ""
        try:
            if self.args.image_hook and self.tasks[key].hook and key not in self.hook_loaded:
                ok = self._hook("ensure", key)
                if ok:
                    with self.lock:
                        self.hook_loaded.add(key)
            if ok:
                code = ("import sys; from runner.taskspec import load_task; from runner.container import "
                        "ensure_checkpoint; print(ensure_checkpoint(load_task(sys.argv[1])))")
                p = subprocess.run([sys.executable, "-B", "-c", code, key], cwd=REPO, capture_output=True,
                                   text=True, timeout=3600, env=self.job_env(None))
                ok, detail = p.returncode == 0, (p.stdout.strip() if p.returncode == 0 else p.stderr[-800:])
        except Exception as exc:  # noqa: BLE001
            ok, detail = False, f"{type(exc).__name__}: {exc}"
        with self.lock:
            self.preparing.discard(key)
            if ok:
                self.prepared.add(key)
            else:
                self.prep_failed[key] = self.prep_failed.get(key, 0) + 1
        self.log("prepared" if ok else "prepare_failed", task=key, detail=detail)

    def _release(self, key: str) -> None:
        self._hook("release", key)
        with self.lock:
            self.hook_loaded.discard(key)
            self.prepared.discard(key)
            self.releasing.discard(key)
        self.log("released", task=key)

    def _spawn(self, fn, key: str) -> None:
        t = threading.Thread(target=fn, args=(key,), daemon=True)
        t.start()
        self.threads = [x for x in self.threads if x.is_alive()] + [t]

    # ---------------------------------------------------------------- jobs
    def job_env(self, replica: str | None) -> dict:
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        if replica:
            env["TEB_TOOLS_URL"] = replica
        if self.shim_dir:
            env.update(PATH=f"{self.shim_dir}:{env.get('PATH', '')}", TEB_REAL_DOCKER=self.real_docker,
                       TEB_DOCKER_SERIAL_RE=self.serial_re, TEB_DOCKER_LOCK=str(self.out / ".checker_serial.lock"))
        return env

    def command(self, job: Job) -> list[str]:
        if self.mode == "reference":
            cmd = [sys.executable, "-B", str(REPO / "utils" / "replay_reference.py"), "--task", job.key,
                   "--out", str(job.adir)]
            if self.args.label_root:
                cmd += ["--label-root", str(self.args.label_root)]
            return cmd
        return [sys.executable, "-B", "-m", "runner", "run", "--model", job.model, "--task", job.key,
                "--runs", "1", "--out", str(job.adir)]

    def _health_loop(self) -> None:
        """The runner aborts a run whose first /health takes > 10 s; keep new attempts off replicas that are slow."""
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        while not self.stop.is_set():
            for url in self.replicas:
                t0 = time.time()
                try:
                    opener.open(f"{url}/health", timeout=10).read()
                    took = time.time() - t0
                except Exception:  # noqa: BLE001
                    took = float("inf")
                with self.lock:
                    self.health[url] = took
                if took > self.args.slow_health:
                    self.log("replica_slow", replica=url, seconds=round(took, 1) if took != float("inf") else None)
            self.stop.wait(15)

    def pick_replica(self, key: str) -> str | None:
        load = Counter(j.replica for j in self.running)
        lane = self.lanes.get(self.tasks[key].lane) if self.tasks[key].lane else None
        candidates = [r for r in self.replicas if self.health.get(r, 0.0) <= self.args.slow_health]
        if lane and lane.per_replica:
            lane_load = Counter(j.replica for j in self.running if self.tasks[j.key].lane == lane.name)
            candidates = [r for r in candidates if lane_load[r] < lane.per_replica]
        return min(candidates, key=lambda r: load[r]) if candidates else None

    def start(self, job: Job, replica: str) -> None:
        job.adir.mkdir(parents=True, exist_ok=False)
        job.replica, job.started = replica, time.time()
        job.deadline = job.started + self.tasks[job.key].max_minutes * 60 + self.args.grace_minutes * 60
        job.log = (job.adir / "launcher.log").open("w")
        cmd = self.command(job)
        job.proc = subprocess.Popen(cmd, cwd=REPO, env=self.job_env(replica), stdout=job.log,
                                    stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        _write_json_atomic(job.adir / "launcher.json", {
            "launcher": VERSION, "model": job.model, "task": job.key, "attempt": job.attempt, "mode": self.mode,
            "replica": replica, "pid": job.proc.pid, "host": self.host, "started": job.started,
            "deadline": job.deadline, "cmd": cmd, "tries": job.tries or job.attempt})
        self.running.append(job)
        self.log("start", model=job.model, task=job.key, attempt=job.attempt, replica=replica)

    def terminate(self, job: Job, why: str) -> None:
        """SIGINT the runner (lets it close its container), stop opencode, then escalate."""
        job.killed = why
        if job.proc.poll() is None:
            _killpg(job.proc.pid, signal.SIGINT)
        for pgid in _opencode_pgids(job.adir):
            _killpg(pgid, signal.SIGTERM)
        try:
            job.proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            _killpg(job.proc.pid, signal.SIGKILL)
            job.proc.wait()
        for pgid in _opencode_pgids(job.adir):
            _killpg(pgid, signal.SIGKILL)

    def finish(self, job: Job) -> None:
        with self.lock:
            if job not in self.running:
                return
            self.running.remove(job)
        job.log.close()
        for pgid in _opencode_pgids(job.adir):   # a runner that died on its own leaves opencode calling the API
            _killpg(pgid, signal.SIGTERM)
        removed = remove_attempt_containers(job.adir, job.replica)
        launch = _read_json(job.adir / "launcher.json") or {}
        launch.update(ended=time.time(), exit_code=job.proc.returncode, killed=job.killed,
                      removed_containers=removed, wall_s=round(time.time() - job.started, 1))
        res = classify_attempt(job.adir, self.mode)
        info = effective(res["outcome"], job.tries or job.attempt)
        launch["outcome"] = {**res, "counts": info["counts"], "rerun": info["rerun"]}
        _write_json_atomic(job.adir / "launcher.json", launch)
        with self.lock:
            self._record(job, res, info, launch)

    def _record(self, job: Job, res: dict, info: dict, launch: dict) -> None:
        m = self.models[job.model]
        self.log("end", model=job.model, task=job.key, attempt=job.attempt, outcome=res["outcome"],
                 score=res.get("checker_score", res.get("score")), wall_min=round(launch["wall_s"] / 60, 1),
                 detail=res.get("detail"))
        if res["outcome"] in BLOCKING:
            m.blocked = res["outcome"]
            self.log("model_blocked", model=job.model, reason=f"{res['outcome']}: fix the provider config, restart")
        if res["outcome"] == "provider_retryable":
            m.cooldown_until = time.time() + self.args.cooldown
        if self.pool and (job.model, job.key) in self.lost:
            self.lost.discard((job.model, job.key))  # another machine owns the pair now: it decides what follows
            self.done[(job.model, job.key)] = {**res, "claim_lost": True}
            return
        tries = job.tries or job.attempt
        if info["rerun"] and tries < self.args.max_attempts and not self.stop.is_set() and not m.blocked:
            nxt = Job(job.model, job.key, job.attempt + 1, job.adir.parent / f"a{job.attempt + 1}", tries=tries + 1)
            self.pending.insert(0, nxt)
            self.log("requeue", model=job.model, task=job.key, attempt=nxt.attempt, why=res["outcome"])
        else:
            self.done[(job.model, job.key)] = {**res, "exhausted": info["rerun"]} if info["rerun"] else res
            if self.pool and not self.stop.is_set():
                self.release_claim(job.model, job.key)

    # ---------------------------------------------------------------- scheduling
    def lane_ok(self, key: str) -> bool:
        name = self.tasks[key].lane
        if not name:
            return True
        lane = self.lanes[name]
        if lane.capacity is not None and sum(self.tasks[j.key].lane == name for j in self.running) >= lane.capacity:
            return False
        return True

    def schedule(self) -> None:
        with self.lock:
            self._schedule()

    def _admitted(self, job: Job) -> bool:
        """Pool: make sure this launcher holds the pair; otherwise move the job out of pending."""
        if not self.pool or (job.model, job.key) in self.claimed:
            return True
        try:
            verdict = self._pool_admit(job)
        except Exception as exc:  # noqa: BLE001  a shared-disk hiccup must not stop the whole launcher
            self.log("pool_error", model=job.model, task=job.key, where="admit",
                     error=f"{type(exc).__name__}: {exc}"[:300])
            verdict = "defer"
        if verdict == "go":
            return True
        self.pending.remove(job)
        if verdict == "defer":
            self.deferred.append(job)
        return False

    def _schedule(self) -> None:
        now = time.time()
        if len(self.running) >= self.args.jobs:
            return
        model_load = Counter(j.model for j in self.running)
        # higher-priority models first (stable: task order is kept within a priority). Without it, the models listed
        # last (e.g. the local p12 models, capped by their own GPU node) never get a slot while API models wait
        for job in sorted(self.pending, key=lambda j: -self.models[j.model].priority):
            if len(self.running) >= self.args.jobs:
                break
            if self.pool and job.held_since and now - job.held_since > 900 and (job.model, job.key) in self.claimed:
                self.log("claim_released_idle", model=job.model, task=job.key)   # e.g. no healthy replica here
                self.release_claim(job.model, job.key)
                job.held_since = 0.0
                self.pending.remove(job); self.deferred.append(job)
                continue
            m = self.models[job.model]
            if m.blocked:
                self.pending.remove(job)
                self.done[(job.model, job.key)] = {"outcome": "auth_error", "detail": "model blocked"}
                if self.pool:
                    self.release_claim(job.model, job.key)
                continue
            if m.cooldown_until > now or model_load[job.model] >= m.concurrency or not self.lane_ok(job.key):
                continue
            if self.pool and m.global_cap is not None \
                    and model_load[job.model] + self.foreign_running[job.model] >= m.global_cap:
                continue                       # all machines together already run this model at its cap
            if self.prep_failed.get(job.key, 0) >= 2:
                self.pending.remove(job)
                self.done[(job.model, job.key)] = {"outcome": "launch_failed", "detail": "task preparation failed"}
                if self.pool:
                    self.release_claim(job.model, job.key)
                continue
            if job.key not in self.prepared:
                if job.key in self.preparing or job.key in self.releasing:
                    continue
                if len(self.preparing) >= self.args.max_prepares:
                    continue
                needs_slot = bool(self.args.image_hook) and self.tasks[job.key].hook and job.key not in self.hook_loaded
                if needs_slot and len(self.hook_loaded | {k for k in self.preparing if self.tasks[k].hook}) \
                        >= self.args.max_image_tasks:
                    continue
                if self.pool and self.pick_replica(job.key) is None:
                    continue                   # this machine could not start it now: do not claim it
                if not self._admitted(job):    # claim first: load images only for a pair this machine will run
                    continue
                with self.lock:
                    self.preparing.add(job.key)
                self._spawn(self._prepare, job.key)
                continue
            replica = self.pick_replica(job.key)
            if replica is None:
                continue
            if not self._admitted(job):        # claims are taken only right before a prepare or a start: no hoarding
                continue
            if self.pool and self._claim_state(job.model, job.key) != "mine":
                self.log("claim_lost_before_start", model=job.model, task=job.key)
                self.claimed.discard((job.model, job.key))
                self.pending.remove(job); self.deferred.append(job)
                continue
            self.pending.remove(job)
            try:
                self.start(job, replica)
            except FileExistsError:               # the attempt dir appeared meanwhile (another machine / by hand)
                self.log("attempt_dir_exists", model=job.model, task=job.key, attempt=job.attempt)
                if self.pool:
                    self.release_claim(job.model, job.key); self.deferred.append(job)
                else:
                    atts = self.attempts(job.model, job.key)
                    job.attempt = self._next_index(atts)
                    job.adir = job.adir.parent / f"a{job.attempt}"
                    self.pending.insert(0, job)
                continue
            model_load[job.model] += 1

    def reap(self) -> None:
        now = time.time()
        for job in list(self.running):
            if job.proc.poll() is None and now > job.deadline:
                self.log("deadline", model=job.model, task=job.key, attempt=job.attempt)
                self.terminate(job, "deadline (task budget + grace) exceeded")
            if job.proc.poll() is not None:
                self.finish(job)
        if self.args.image_hook:
            with self.lock:
                self._release_idle()

    def _release_idle(self) -> None:
        busy = {j.key for j in self.pending} | {j.key for j in self.running}
        for key in list(self.hook_loaded):
            if key not in busy and key not in self.releasing and key not in self.preparing:
                self.releasing.add(key)
                self._spawn(self._release, key)

    def status(self) -> dict:
        per_model = defaultdict(Counter)
        for (model, _), res in self.done.items():
            per_model[model][res.get("outcome", "?")] += 1
        for j in self.running:
            per_model[j.model]["running"] += 1
        for j in self.pending:
            per_model[j.model]["pending"] += 1
        st = {"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "mode": self.mode, "running": len(self.running),
              "pending": len(self.pending), "done": len(self.done), "replicas": self.replicas,
              "images_loaded": sorted(self.hook_loaded), "per_model": {k: dict(v) for k, v in per_model.items()}}
        name = f"launcher_status.{self.host}.json" if self.pool else "launcher_status.json"
        st.update(host=self.host, deferred=len(self.deferred), claimed=len(self.claimed))
        tmp = self.out / (name + ".tmp")
        tmp.write_text(json.dumps(st, indent=1))
        tmp.replace(self.out / name)
        return st

    def run(self) -> int:
        self.out.mkdir(parents=True, exist_ok=True)
        # pool launchers share .launcher.lock (LOCK_SH), a non-pool launcher needs it alone (LOCK_EX): the two modes
        # can never run on one --out at the same time (flock on the shared disk works across machines)
        self.mode_lock = (self.out / ".launcher.lock").open("a")
        try:
            fcntl.flock(self.mode_lock, (fcntl.LOCK_SH if self.pool else fcntl.LOCK_EX) | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"{self.out}/.launcher.lock is held by a launcher "
                             + ("WITHOUT --pool: stop it first" if self.pool else "(another one, or pool launchers)"))
        if self.pool:
            self.host_lock = (self.out / f".launcher.{self.host}.lock").open("a")
            try:
                fcntl.flock(self.host_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit(f"a pool launcher with identity {self.host} already runs on {self.out}")
        self.events = (self.out / (f"launcher_events.{self.host}.jsonl" if self.pool else "launcher_events.jsonl")).open("a")
        self.shim_dir = None
        if self.checker_serial:
            self.real_docker = shutil.which("docker")
            self.serial_re = checker_serial_regex(self.checker_serial)
            self.shim_dir = str(self.out / ".shim")
            Path(self.shim_dir).mkdir(exist_ok=True)
            shim = Path(self.shim_dir) / "docker"
            tmp = shim.with_name(f".docker.{self.host}.{os.getpid()}")   # other machines exec it: replace atomically
            tmp.write_text(SHIM)
            tmp.chmod(0o755)
            os.replace(tmp, shim)
        self.plan()
        if self.args.dry_run:
            for j in self.pending[:40]:
                print("would run:", j.model, j.key, f"a{j.attempt}", "lane=" + str(self.tasks[j.key].lane))
            print(f"... {len(self.pending)} attempts queued; done/final {len(self.done)}")
            return 0

        def on_signal(signum, _frame):      # no locks/IO here: the main loop logs it
            self.stop_signal = signal.Signals(signum).name
            self.stop.set()
        signal.signal(signal.SIGINT, on_signal)
        signal.signal(signal.SIGTERM, on_signal)
        threading.Thread(target=self._health_loop, daemon=True).start()
        if self.pool:
            threading.Thread(target=self._claim_heartbeat, daemon=True).start()
        last_status = 0
        try:
            while (self.pending or self.running or self.preparing or self.deferred) and not self.stop.is_set():
                self.reap()
                if self.pool and time.time() >= self.next_recheck:
                    with self.lock:
                        self._recheck_deferred()
                    self.next_recheck = time.time() + self.args.pool_recheck
                if self.pool and time.time() >= self.next_global:
                    with self.lock:
                        self._refresh_global()
                    self.next_global = time.time() + 60
                self.schedule()
                if time.time() - last_status > 30:
                    self.status(); last_status = time.time()
                time.sleep(1)
        except BaseException as exc:      # never leave runners/opencode/containers behind on a launcher crash
            self.log("launcher_error", error=f"{type(exc).__name__}: {exc}")
            self.stop.set()
        if self.stop_signal:
            self.log("signal", signal=self.stop_signal, running=len(self.running))
        if self.stop.is_set():
            def stop_job(j):
                self.terminate(j, "launcher stopped")
                self.finish(j)
            threads = [threading.Thread(target=stop_job, args=(j,)) for j in list(self.running)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        self.reap()
        for t in list(self.threads):          # let prepare/release hooks finish (images must not be half-released)
            t.join(timeout=900)
        if self.pool:                          # unfinished pairs go back to the pool at once
            for model, key in list(self.claimed):
                self.release_claim(model, key)
        st = self.status()
        self.log("exit", **{m: dict(c) for m, c in st["per_model"].items()})
        return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, required=True, help="YAML: suite, models (+ concurrency), lanes, tools")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mode", choices=("model", "reference"), default="model")
    ap.add_argument("--suite", help="override the config's suite")
    ap.add_argument("--jobs", type=int, default=16, help="max concurrent attempts on this machine")
    ap.add_argument("--tools", help="comma-separated tool-server URLs, or 'auto' (compose replicas); default: config")
    ap.add_argument("--models", help="comma-separated subset of the config's models")
    ap.add_argument("--tasks", help="comma-separated subset of the suite's task keys")
    ap.add_argument("--max-attempts", type=int, default=3, help="per model x task, counting re-runs")
    ap.add_argument("--only-failed", action="store_true",
                    help="schedule only pairs that already have attempts and whose last attempt is not counted")
    ap.add_argument("--grace-minutes", type=float, default=60, help="added to the task budget before a hard kill (covers archiving + scoring; heavy verifiers can take minutes)")
    ap.add_argument("--cooldown", type=float, default=120, help="seconds a model pauses after a 429/5xx attempt")
    ap.add_argument("--image-hook", help="command called as `<hook> ensure|release <task key>` around a task's runs "
                                         "(for machines that keep per-task images outside dockerd)")
    ap.add_argument("--max-image-tasks", type=int, default=12, help="tasks whose hook images may be loaded at once")
    ap.add_argument("--max-prepares", type=int, default=4, help="concurrent task preparations (checkpoint builds)")
    ap.add_argument("--slow-health", type=float, default=4.0,
                    help="seconds; a replica whose /health is slower gets no new attempt (the runner gives it 10 s)")
    ap.add_argument("--label-root", type=Path, help="reference mode: tree that labels the replays (frozen release)")
    ap.add_argument("--pool", action="store_true",
                    help="several machines share --out: claim each (model, task) pair on the shared disk before its "
                         "first attempt (no pair runs twice; machines may join or leave at any time)")
    ap.add_argument("--pool-id", help="pool identity of this launcher (default: hostname; tests only)")
    ap.add_argument("--claim-stale-minutes", type=float, default=10,
                    help="pool: a claim whose owner stopped refreshing it for this long may be taken over")
    ap.add_argument("--pool-recheck", type=float, default=120, help="pool: seconds between re-checks of held pairs")
    ap.add_argument("--orphan-silence-minutes", type=float, default=90,
                    help="pool: another machine's unfinished attempt is taken over only after its deadline (start + "
                         "task budget + grace) and after nothing in it changed for this long (and its claim is no longer kept fresh)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config, args.suite)
    return Launcher(args, cfg).run()


if __name__ == "__main__":
    sys.exit(main())
