"""opencode harness adapter: a pinned opencode on the host, all built-in tools disabled, only TAE-Bench's MCP tools.

The model under test is `--model <provider>/<model-id>`, passed straight to `opencode run -m`. The provider
(endpoint + key) is NOT defined by TAE-Bench — the operator configures it once in their own opencode config
(`$XDG_CONFIG_HOME/opencode/opencode.json`, default ~/.config/opencode; override with TEB_OPENCODE_CONFIG_HOME).
TAE-Bench writes only a small per-run overlay (OPENCODE_CONFIG) that layers: the TAE-Bench MCP (with this run's X-TEB-Run-Id),
the teb agent + system prompt, and the disabling of every opencode built-in tool. opencode merges the two.
Data/state dirs are per-run (sessions don't pollute the operator's opencode); the npm/provider cache is shared.
"""

import json
import os
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from runner import config
from runner.policy import LOCAL_TOOLS, NETWORK_TOOLS

# Where opencode reads the operator's provider config from ($XDG_CONFIG_HOME/opencode/opencode.json).
CONFIG_HOME = Path(os.environ.get("TEB_OPENCODE_CONFIG_HOME", str(Path.home() / ".config")))

OPENCODE_VERSION = "1.18.31"
NAME = f"opencode-{OPENCODE_VERSION}"
SYSTEM_PROMPT = (Path(__file__).with_name("system_prompt.md")).read_text()
# Every built-in tool of opencode 1.18.31 (see docs/reference/opencode-1.18.31-builtin-tools.json).
BUILTIN_TOOLS = ["bash", "read", "write", "edit", "glob", "grep", "task", "todowrite", "skill", "webfetch",
                 "websearch", "question", "list", "patch", "multiedit", "lsp", "codesearch", "apply_patch", "plan",
                 "list_mcp_resources", "list_mcp_resource_templates", "read_mcp_resource"]
ISOLATION_ENV = {name: "1" for name in [
    "OPENCODE_DISABLE_MODELS_FETCH", "OPENCODE_DISABLE_DEFAULT_PLUGINS", "OPENCODE_DISABLE_CLAUDE_CODE",
    "OPENCODE_DISABLE_EXTERNAL_SKILLS", "OPENCODE_DISABLE_PROJECT_CONFIG", "OPENCODE_DISABLE_LSP_DOWNLOAD",
    "OPENCODE_DISABLE_AUTOUPDATE", "OPENCODE_DISABLE_SHARE", "OPENCODE_DISABLE_AUTOCOMPACT"]}
SHARED_CACHE = config.TEB_ROOT / ".cache" / "opencode-harness"
# opencode's own project directory. It is shown to the model in opencode's <env> block, so it is a fixed, empty
# path unrelated to the run (the task files live in the task container under /workspace).
HARNESS_CWD = Path("/tmp/teb-harness-cwd")


def build_overlay(run_id: str, provider_config: dict | None = None,
                  allowed_tools: list[str] | None = None) -> dict:
    """The per-run overlay merged onto the operator's opencode config: TAE-Bench MCP (tagged with this run's id),
    the teb agent + system prompt, and every built-in tool disabled. No provider/model — those come from the
    operator's config and `-m`. `provider_config` is only used by the harness self-check (inline mock provider)."""
    allowed = allowed_tools if allowed_tools is not None else sorted(LOCAL_TOOLS | NETWORK_TOOLS)
    # "invalid" is opencode's internal tool for calls it cannot parse or route (wrong tool name, broken argument JSON).
    # It is never offered to the model; enabled, the model gets the actual problem back ("Model tried to call
    # unavailable tool 'submit_answer'", or the JSON error) instead of an opaque "unavailable tool 'invalid'".
    disabled = {"*": False, **{name: False for name in BUILTIN_TOOLS}, "invalid": True,
                **{f"teb_{name}": True for name in allowed}}
    overlay = {
        "$schema": "https://opencode.ai/config.json",
        "autoupdate": False,
        "share": "disabled",
        "mcp": {"teb": {"type": "remote", "url": config.TOOLS_URL + "/mcp", "enabled": True, "oauth": False,
                        "timeout": 900_000, "headers": {"X-TEB-Run-Id": run_id}}},
        "tools": disabled,
        "permission": {name: "deny" for name in ["edit", "bash", "webfetch", "websearch", "question",
                                                 "external_directory", "task", "skill", "todowrite"]},
        "agent": {"teb": {"mode": "primary", "description": "TEB benchmark agent", "prompt": SYSTEM_PROMPT,
                          "tools": disabled}},
        "default_agent": "teb",
    }
    if provider_config:
        overlay["provider"] = provider_config
    return overlay


def _env(home: Path) -> dict:
    # CONFIG_HOME = operator's opencode config (holds the provider); DATA/STATE per-run (don't touch their sessions);
    # OPENCODE_CONFIG = our overlay, which opencode merges on top of $XDG_CONFIG_HOME/opencode/opencode.json.
    env = {**os.environ, **ISOLATION_ENV,
           "XDG_CONFIG_HOME": str(CONFIG_HOME), "XDG_DATA_HOME": str(home / "data"),
           "XDG_STATE_HOME": str(home / "state"), "XDG_CACHE_HOME": str(SHARED_CACHE),
           "OPENCODE_CONFIG": str(home / "opencode.json")}
    no_proxy = {"127.0.0.1", "localhost", *filter(None, env.get("NO_PROXY", "").split(","))}
    env["NO_PROXY"] = env["no_proxy"] = ",".join(sorted(no_proxy))
    return env


POLL_S = 10            # how often the run state is checked while opencode runs
STOP_GRACE_S = 60      # time opencode gets to end by itself after the run is over (submitted / budget used up)


def _run_state(run_id: str) -> dict:
    """The tool server's view of the run (finished, in_flight); {} if it cannot be read (then nothing is stopped)."""
    from runner.container import tools_request
    try:
        return tools_request(f"/v1/runs/{run_id}", timeout=10) or {}
    except Exception:  # noqa: BLE001
        return {}


def _opencode(*args: str) -> list[str]:
    return ["npx", "-y", f"opencode-ai@{OPENCODE_VERSION}", *args]


@dataclass
class HarnessResult:
    exit_code: int | None
    timed_out: bool
    session_path: Path | None
    events_path: Path
    session_export_error: str | None = None
    stopped_after_finish: str | None = None   # 'submitted' / 'budget': opencode was stopped once the run was over


def run(prompt: str, run_id: str, model: str, out_dir: Path, timeout_s: float,
        provider_config: dict | None = None, allowed_tools: list[str] | None = None) -> HarnessResult:
    """Run one task with opencode; writes events.jsonl, stderr.log and session.json into out_dir.
    `model` is a <provider>/<model-id> spec passed to `opencode run -m`."""
    home = (out_dir / "harness").resolve()  # opencode runs with cwd=HARNESS_CWD; its config/XDG paths must be absolute
    work = HARNESS_CWD
    for path in (home / "data", home / "state", work, SHARED_CACHE):
        path.mkdir(parents=True, exist_ok=True)
    (home / "opencode.json").write_text(json.dumps(build_overlay(run_id, provider_config, allowed_tools), indent=2))
    env = _env(home)
    events_path, stderr_path = out_dir / "events.jsonl", out_dir / "stderr.log"
    with events_path.open("w") as events, stderr_path.open("w") as stderr:
        # The prompt goes in on stdin: as a command-line argument opencode wraps it in quotes and escapes every `"`,
        # so the model would not see the task text verbatim.
        proc = subprocess.Popen(_opencode("run", "--format", "json", "-m", model, "--agent", "teb"),
                                cwd=work, env=env, stdin=subprocess.PIPE, stdout=events, stderr=stderr,
                                start_new_session=True)
        try:
            proc.stdin.write(prompt.encode("utf-8"))
            proc.stdin.close()
        except BrokenPipeError:
            pass
        timed_out, stopped_after_finish = False, None
        deadline, over_since = time.monotonic() + timeout_s, None
        while True:
            try:
                proc.wait(timeout=min(POLL_S, max(0.1, deadline - time.monotonic())))
                break
            except subprocess.TimeoutExpired:
                pass
            now = time.monotonic()
            if now >= deadline:
                timed_out = True
                break
            # Once the tool server says the run is over (answer submitted or step budget used up) and no call is in
            # flight, nothing the model does can change the result: give it STOP_GRACE_S to end on its own, then
            # stop it instead of letting it burn time and tokens until the time budget.
            state = _run_state(run_id)
            if state.get("finished") in ("submitted", "budget") and not state.get("in_flight"):
                over_since = over_since or now
                if now - over_since >= STOP_GRACE_S:
                    stopped_after_finish = state["finished"]
                    break
            else:
                over_since = None
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
    session_id = None
    for line in events_path.read_text().splitlines():
        try:
            session_id = json.loads(line).get("sessionID") or session_id
        except json.JSONDecodeError:
            continue
        if session_id:
            break
    export_error = None
    try:
        session_path = export_session(session_id, out_dir, env) if session_id else None
    except (OSError, subprocess.SubprocessError) as exc:
        session_path = None
        export_error = type(exc).__name__
    config_path = home / "opencode.json"
    redacted = json.loads(config_path.read_text())
    for prov in (redacted.get("provider") or {}).values():  # overlay usually has no provider; redact if any
        if isinstance(prov, dict) and "apiKey" in (prov.get("options") or {}):
            prov["options"]["apiKey"] = "***"
    config_path.write_text(json.dumps(redacted, indent=2))
    return HarnessResult(exit_code=proc.returncode, timed_out=timed_out, session_path=session_path,
                         events_path=events_path, session_export_error=export_error,
                         stopped_after_finish=stopped_after_finish)


def export_session(session_id: str, out_dir: Path, env: dict | None = None) -> Path | None:
    """Export a session to out_dir/session.json. stdout goes straight to a file: piped output can be cut short."""
    env = env or _env(out_dir / "harness")
    raw = out_dir / "session.export.txt"
    with raw.open("w") as fh:
        done = subprocess.run(_opencode("export", session_id), cwd=HARNESS_CWD, env=env, stdout=fh,
                              stderr=subprocess.DEVNULL, timeout=300)
    text = raw.read_text()
    raw.unlink()
    if done.returncode != 0 or "{" not in text:
        return None
    body = text[text.index("{"):]
    try:
        json.loads(body)
    except json.JSONDecodeError:  # keep what was exported for inspection, but do not break the run
        (out_dir / "session.partial.json").write_text(body)
        return None
    session_path = out_dir / "session.json"
    session_path.write_text(body)
    return session_path


def usage(session_path: Path | None) -> dict:
    """Token usage and turn count from an exported opencode session."""
    totals = {"input": 0, "output": 0, "reasoning": 0, "cache_read": 0, "cache_write": 0, "turns": 0, "cost": 0.0}
    if not session_path or not session_path.exists():
        return totals
    session = json.loads(session_path.read_text())
    for message in session.get("messages", []):
        for part in message.get("parts", []):
            if part.get("type") != "step-finish":
                continue
            tokens = part.get("tokens") or {}
            totals["turns"] += 1
            for key in ("input", "output", "reasoning"):
                totals[key] += tokens.get(key) or 0
            cache = tokens.get("cache") or {}
            totals["cache_read"] += cache.get("read") or 0
            totals["cache_write"] += cache.get("write") or 0
            totals["cost"] += part.get("cost") or 0
    return totals


def final_text(session_path: Path | None) -> str:
    if not session_path or not session_path.exists():
        return ""
    session = json.loads(session_path.read_text())
    texts = [p.get("text", "") for m in session.get("messages", []) if m.get("info", {}).get("role") == "assistant"
             for p in m.get("parts", []) if p.get("type") == "text"]
    return texts[-1] if texts else ""
