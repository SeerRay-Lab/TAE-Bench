"""File operations inside the task container, run by exec_server.py as the unprivileged task user.

One JSON request on stdin, one JSON reply on stdout. Permissions are the task user's, exactly as for shell/python.
Relative paths are relative to /workspace.
    {"op": "stat",  "path"}                  -> {"exists", "type": "file"|"dir"|"other", "size", "mtime_ns"}
    {"op": "read",  "path"}                  -> {"data_b64", "size", "mtime_ns"}
    {"op": "write", "path", "data_b64"}      -> {"created", "size", "mtime_ns"}   (creates parent directories)
    {"op": "list",  "path"}                  -> {"entries": [{"name", "type"}]}
    {"op": "walk",  "path", "max_files"}     -> {"files": [{"path", "size", "mtime_ns"}]}
    {"op": "rg",    "args", "cwd"}           -> {"stdout_b64", "returncode"}
Errors: {"error": {"code": ..., "message": ...}} with FILE_NOT_FOUND / PERMISSION_DENIED / INVALID_ARGS / TOOL_FAILED.
"""

import base64
import json
import os
import subprocess
import sys
from pathlib import Path

WORKSPACE = Path("/workspace")
MAX_READ = 64 * 1024 * 1024


class OpError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code, self.message = code, message


def _path(raw) -> Path:
    if not isinstance(raw, str) or not raw.strip():
        raise OpError("INVALID_ARGS", "path must be a non-empty string")
    p = Path(raw.strip())
    return p if p.is_absolute() else WORKSPACE / p


def _kind(p: Path) -> str:
    return "dir" if p.is_dir() else "file" if p.is_file() else "other"


def op_stat(req):
    p = _path(req.get("path"))
    try:
        st = p.stat()
    except FileNotFoundError:
        return {"exists": False}
    return {"exists": True, "type": _kind(p), "size": st.st_size, "mtime_ns": st.st_mtime_ns}


def op_read(req):
    p = _path(req.get("path"))
    if p.is_dir():
        raise OpError("INVALID_ARGS", f"is a directory: {p}")
    st = p.stat()
    if st.st_size > MAX_READ:
        raise OpError("INVALID_ARGS", f"file larger than {MAX_READ} bytes: {p}")
    return {"data_b64": base64.b64encode(p.read_bytes()).decode(), "size": st.st_size, "mtime_ns": st.st_mtime_ns}


def op_write(req):
    p = _path(req.get("path"))
    if p.is_dir():
        raise OpError("INVALID_ARGS", f"is a directory: {p}")
    created = not p.exists()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(base64.b64decode(req.get("data_b64") or ""))
    st = p.stat()
    return {"created": created, "size": st.st_size, "mtime_ns": st.st_mtime_ns}


def op_list(req):
    p = _path(req.get("path"))
    if not p.is_dir():
        raise OpError("INVALID_ARGS", f"not a directory: {p}")
    return {"entries": [{"name": c.name, "type": _kind(c)} for c in sorted(p.iterdir(), key=lambda c: c.name)]}


def op_walk(req):
    p = _path(req.get("path"))
    limit = int(req.get("max_files") or 5000)
    files = []
    for dirpath, dirnames, filenames in os.walk(p):
        dirnames.sort()
        for name in sorted(filenames):
            full = Path(dirpath) / name
            if full.is_symlink() or not full.is_file():
                continue
            st = full.stat()
            files.append({"path": str(full), "size": st.st_size, "mtime_ns": st.st_mtime_ns})
            if len(files) > limit:
                raise OpError("INVALID_ARGS", f"more than {limit} files under {p}")
    return {"files": files}


def op_rg(req):
    args = req.get("args")
    if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
        raise OpError("INVALID_ARGS", "args must be a list of strings")
    cwd = _path(req.get("cwd") or "/workspace")
    proc = subprocess.run(["rg", *args], cwd=cwd, capture_output=True, timeout=120)
    return {"stdout_b64": base64.b64encode(proc.stdout[:16 * 1024 * 1024]).decode(), "returncode": proc.returncode}


OPS = {"stat": op_stat, "read": op_read, "write": op_write, "list": op_list, "walk": op_walk, "rg": op_rg}


def main() -> None:
    try:
        req = json.loads(sys.stdin.read() or "{}")
        fn = OPS.get(req.get("op"))
        if fn is None:
            raise OpError("INVALID_ARGS", f"unknown op {req.get('op')!r}")
        reply = fn(req)
    except OpError as exc:
        reply = {"error": {"code": exc.code, "message": exc.message}}
    except FileNotFoundError as exc:
        reply = {"error": {"code": "FILE_NOT_FOUND", "message": f"not found: {exc.filename}"}}
    except PermissionError as exc:
        reply = {"error": {"code": "PERMISSION_DENIED", "message": f"permission denied: {exc.filename}"}}
    except (IsADirectoryError, NotADirectoryError) as exc:
        reply = {"error": {"code": "INVALID_ARGS", "message": str(exc)}}
    except Exception as exc:  # noqa: BLE001 - reported to the caller
        reply = {"error": {"code": "TOOL_FAILED", "message": f"{type(exc).__name__}: {exc}"}}
    sys.stdout.write(json.dumps(reply))


if __name__ == "__main__":
    main()
