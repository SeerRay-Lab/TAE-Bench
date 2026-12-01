"""Execution service of a TAE-Bench task container: the one machine a benchmark run works on.

Runs as root and executes every command as the unprivileged task user in its own process group, with /workspace
as the working directory. Only requests carrying the run's token are accepted.
    POST /exec {"mode": "shell"|"python", "command"|"code": str, "timeout_ms": int, "workdir": str|null}
    -> {"exit_code": int|null, "output": str, "timed_out": bool, "duration_ms": float, "output_bytes": int}
    POST /fs {"op": ..., ...}        file operations as the task user (see fsop.py); used by the file tools and by
                                     teb-tools to fetch inputs / write back outputs of its analysis tools
    POST /configure {"roots": [...], "probes": {name: command}}   tracked state; takes snapshot step_0
    POST /snapshot {"step": int|"final"}  records files changed under the tracked roots since the last snapshot
                                     and the output of every probe, under SNAP_DIR/step_<n>/ (root-only; exported
                                     by the host with `docker cp` after the run)
"""

import json
import os
import pwd
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

WORKSPACE = Path("/workspace")
SNAP_DIR = Path("/var/teb/snap")
FSOP = "/opt/teb/fsop.py"
DEFAULT_ROOTS = ["/workspace", "/home", "/tmp", "/etc"]
SKIP = ("/workspace/_teb/", "/tmp/teb_")      # protocol files and exec_server's own temp scripts
MAX_SNAP_FILE = 64 * 1024 * 1024
STATE = {"roots": list(DEFAULT_ROOTS), "probes": {}, "index": None}
STATE_LOCK = threading.Lock()
TOKEN = os.environ.pop("TEB_EXEC_TOKEN", "")
TASK_USER = pwd.getpwnam(os.environ.get("TEB_TASK_USER", "task"))
MAX_OUTPUT_BYTES = 8 * 1024 * 1024
MAX_TIMEOUT_MS = 600_000
CHILD_ENV = {
    "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin", "HOME": TASK_USER.pw_dir, "USER": TASK_USER.pw_name,
    "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8", "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8",
    "MPLBACKEND": "Agg", "TMPDIR": "/tmp",
}
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS")


def _cpu_quota() -> int | None:
    """CPUs granted by the container's CFS quota (`--cpus`), rounded up; None when unlimited or unreadable."""
    try:  # cgroup v2: "<quota> <period>" or "max <period>"
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()[:2]
        if quota != "max" and int(period) > 0:
            return max(1, -(-int(quota) // int(period)))
        return None
    except (OSError, ValueError):
        pass
    try:  # cgroup v1
        quota = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text())
        period = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text())
        if quota > 0 and period > 0:
            return max(1, -(-quota // period))
    except (OSError, ValueError):
        pass
    return None


def _thread_value(preset: str | None, quota: int | None) -> str | None:
    if preset and preset.strip().isdigit() and int(preset) > 0:
        return str(min(int(preset), quota)) if quota else preset.strip()
    if preset:            # non-numeric preset: leave it alone
        return preset
    return str(quota) if quota else None


CPU_QUOTA = _cpu_quota()
for _name in THREAD_VARS:
    _value = _thread_value(os.environ.get(_name), CPU_QUOTA)
    if _value:
        CHILD_ENV[_name] = _value


def _demote() -> None:
    os.setsid()
    os.setgroups([])
    os.setgid(TASK_USER.pw_gid)
    os.setuid(TASK_USER.pw_uid)


class BadRequest(Exception):
    pass


def _workdir(raw: str | None) -> Path:
    if not raw:
        return WORKSPACE
    candidate = Path(raw)
    path = (candidate if candidate.is_absolute() else WORKSPACE / candidate).resolve()
    if path != WORKSPACE and WORKSPACE not in path.parents:
        raise BadRequest(f"workdir must be inside /workspace: {raw}")
    if not path.is_dir():
        raise BadRequest(f"workdir does not exist: {raw}")
    return path


def run(request: dict) -> dict:
    mode = request.get("mode")
    timeout_ms = int(request.get("timeout_ms") or 120_000)
    if not 0 < timeout_ms <= MAX_TIMEOUT_MS:
        raise BadRequest(f"timeout_ms must be between 1 and {MAX_TIMEOUT_MS}")
    cwd = _workdir(request.get("workdir"))
    script = None
    if mode == "shell":
        argv = ["/bin/bash", "-c", str(request.get("command") or "")]
    elif mode == "python":
        fd, script = tempfile.mkstemp(prefix="teb_", suffix=".py", dir="/tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(str(request.get("code") or ""))
        os.chmod(script, 0o644)
        argv = ["/usr/local/bin/python3", script]
    else:
        raise BadRequest("mode must be shell or python")

    started = time.monotonic()
    proc = subprocess.Popen(argv, cwd=cwd, env=CHILD_ENV, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, preexec_fn=_demote)
    chunks, size = [], 0

    def pump():
        nonlocal size
        for block in iter(lambda: proc.stdout.read(65536), b""):
            if size < MAX_OUTPUT_BYTES:
                chunks.append(block[:MAX_OUTPUT_BYTES - size])
            size += len(block)

    reader = threading.Thread(target=pump, daemon=True)
    reader.start()
    timed_out = False
    try:
        proc.wait(timeout=timeout_ms / 1000)
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
    reader.join(timeout=5)
    if script:
        Path(script).unlink(missing_ok=True)
    output = b"".join(chunks).decode("utf-8", "replace")
    if size > MAX_OUTPUT_BYTES:
        output += f"\n...[output cut at {MAX_OUTPUT_BYTES} bytes of {size}]"
    return {"exit_code": None if timed_out else proc.returncode, "output": output, "timed_out": timed_out,
            "duration_ms": round((time.monotonic() - started) * 1000, 1), "output_bytes": size}


def fs(request: dict) -> dict:
    proc = subprocess.run(["/usr/local/bin/python3", FSOP], input=json.dumps(request).encode(), cwd=WORKSPACE,
                          env=CHILD_ENV, capture_output=True, preexec_fn=_demote, timeout=180)
    try:
        return json.loads(proc.stdout or b"{}")
    except ValueError:
        return {"error": {"code": "TOOL_FAILED", "message": proc.stderr.decode("utf-8", "replace")[-500:]}}


def _scan() -> dict[str, tuple[int, int]]:
    files = {}
    for root in STATE["roots"]:
        for dirpath, dirnames, filenames in os.walk(root):
            if dirpath.startswith(str(SNAP_DIR)):
                dirnames[:] = []
                continue
            for name in filenames:
                full = os.path.join(dirpath, name)
                if full.startswith(SKIP) or os.path.islink(full):
                    continue
                try:
                    st = os.stat(full)
                except OSError:
                    continue
                files[full] = (st.st_size, st.st_mtime_ns)
    return files


def _probes() -> dict:
    out = {}
    for name, command in STATE["probes"].items():
        # HISTFILE=/dev/null: an interactive probe shell (bash -ic) must not write ~/.bash_history
        result = run({"mode": "shell", "command": "export HISTFILE=/dev/null; " + command, "timeout_ms": 30_000})
        out[name] = {"output": result["output"], "exit_code": result["exit_code"]}
    return out


def snapshot(step) -> dict:
    with STATE_LOCK:
        now = _scan()
        before = STATE["index"] or {}
        changed = sorted(p for p, sig in now.items() if before.get(p) != sig)
        deleted = sorted(p for p in before if p not in now)
        dest = SNAP_DIR / f"step_{step}"
        dest.mkdir(parents=True, exist_ok=True)
        skipped = []
        for path in changed:
            if now[path][0] > MAX_SNAP_FILE:
                skipped.append(path)
                continue
            target = dest / path.lstrip("/")
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                shutil.copy2(path, target)
            except OSError:
                skipped.append(path)
        probes = _probes()
        (dest / "_manifest.json").write_text(json.dumps(
            {"changed": changed, "deleted": deleted, "too_large": skipped, "probes": probes}, ensure_ascii=False))
        STATE["index"] = _scan() if probes else now  # side effects of probes are not attributed to the next step
        return {"changed": len(changed), "deleted": len(deleted), "probes": list(probes)}


def configure(request: dict) -> dict:
    roots = request.get("roots") or DEFAULT_ROOTS
    probes = request.get("probes") or {}
    if not all(isinstance(r, str) and r.startswith("/") for r in roots):
        raise BadRequest("roots must be absolute paths")
    if not isinstance(probes, dict) or not all(isinstance(v, str) for v in probes.values()):
        raise BadRequest("probes must map names to shell commands")
    with STATE_LOCK:
        STATE.update(roots=list(roots), probes=dict(probes), index=None)
        shutil.rmtree(SNAP_DIR, ignore_errors=True)
        SNAP_DIR.mkdir(parents=True)
        os.chmod(SNAP_DIR.parent, 0o700)
    return snapshot(0)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, status: int, payload: dict) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._send(200, {"ok": True}) if self.path == "/health" else self._send(404, {"error": "not found"})

    def do_POST(self):
        routes = {"/exec": run, "/fs": fs, "/configure": configure,
                  "/snapshot": lambda r: snapshot(r.get("step"))}
        if self.path not in routes:
            return self._send(404, {"error": "not found"})
        if not TOKEN or self.headers.get("X-TEB-Exec-Token") != TOKEN:
            return self._send(403, {"error": "forbidden"})
        try:
            request = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            self._send(200, routes[self.path](request))
        except BadRequest as exc:
            self._send(400, {"error": str(exc)})
        except Exception as exc:  # noqa: BLE001
            self._send(500, {"error": f"{type(exc).__name__}: {exc}"})


if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", 8000), Handler).serve_forever()
