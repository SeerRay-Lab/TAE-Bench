"""Paths the model passes in, and where the files behind them live.

Remote mode (a registered run with an execution environment): the run's files live in its task container, the one
machine the run works on. Relative paths mean /workspace/...; absolute paths may point anywhere the task user can
read. Tools here work on a local mirror under the run root (<run root>/fs/<absolute path>): resolve_path fetches the
file from the container when it changed there, and sync_uploads writes files that a tool created or changed in the
mirror back into the container (as the task user, so permissions are those of the machine). The mirror is a cache
only: the container is the state.

Local mode (smoke tests, fixtures, calls outside a run): paths resolve inside the server workspace as before.
"""

import contextvars
import os
import posixpath
import uuid
from pathlib import Path

from teb_tools.core import config, remote
from teb_tools.core.errors import ToolError

VIRTUAL_ROOT = "/workspace"
root_var: contextvars.ContextVar[Path | None] = contextvars.ContextVar("teb_root", default=None)
remote_var: contextvars.ContextVar = contextvars.ContextVar("teb_remote", default=None)  # the Run, in remote mode
# Owner of files the server creates in a run root, so code running in the task container can modify them.
TASK_UID = int(os.environ.get("TEB_TASK_UID", "1001"))
TASK_HOME = os.environ.get("TEB_TASK_HOME", "/home/task")
MAX_MATERIALIZE_BYTES = 500 * 1024 * 1024


# ------------------------------------------------------------------------------------------------ remote mirror
def _run():
    return remote_var.get()


def _mirror_base() -> Path:
    return (root_var.get() or config.WORKSPACE).resolve() / "fs"


def to_remote(user_path: str) -> str:
    """The absolute path in the task container that a model-supplied path means."""
    text = user_path.strip()
    if text == "~" or text.startswith("~/"):   # the task user's home, as in a shell
        text = TASK_HOME + text[1:]
    joined = text if text.startswith("/") else posixpath.join(VIRTUAL_ROOT, text)
    return posixpath.normpath(joined)


def local_of(remote_path: str) -> Path:
    return _mirror_base() / remote_path.lstrip("/")


def remote_of(local: Path) -> str | None:
    try:
        return "/" + local.resolve().relative_to(_mirror_base()).as_posix()
    except ValueError:
        return None


def _sigs(run) -> dict:
    if not hasattr(run, "_mirror_sigs"):
        run._mirror_sigs = {}   # local path -> (size, mtime_ns) of the local copy right after a fetch or upload
    return run._mirror_sigs


def _local_sig(path: Path) -> tuple[int, int]:
    st = path.stat()
    return st.st_size, st.st_mtime_ns


def _fetch(run, remote_path: str, local: Path, remote_sig: tuple[int, int]) -> None:
    fetched = getattr(run, "_fetched", None)
    if fetched is None:
        fetched = run._fetched = {}    # local path -> remote (size, mtime_ns) it was fetched at
    if local.is_file() and fetched.get(str(local)) == remote_sig and _sigs(run).get(str(local)) == _local_sig(local):
        return
    data, size, mtime = remote.read_bytes(run, remote_path)
    local.parent.mkdir(parents=True, exist_ok=True)
    tmp = local.with_name(f".{local.name}.{uuid.uuid4().hex[:8]}.part")
    tmp.write_bytes(data)
    os.replace(tmp, local)   # atomic: a concurrent reader sees the old or the new file, never half of one
    fetched[str(local)] = (size, mtime)
    _sigs(run)[str(local)] = _local_sig(local)


def _materialize(run, remote_dir: str) -> None:
    listing = remote.fs(run, "walk", path=remote_dir)["files"]
    total = 0
    for item in listing:
        if "/_teb/" in item["path"] + "/":
            continue
        total += item["size"]
        if total > MAX_MATERIALIZE_BYTES:
            raise ToolError("INVALID_ARGS", f"directory larger than {MAX_MATERIALIZE_BYTES} bytes: {remote_dir}")
        _fetch(run, item["path"], local_of(item["path"]), (item["size"], item["mtime_ns"]))


def remote_stat(remote_path: str) -> dict:
    return remote.fs(_run(), "stat", path=remote_path)


def sync_uploads(run) -> list[str]:
    """Write every mirror file that a tool created or changed back into the task container."""
    base = _mirror_base()
    if not base.exists():
        return []
    sigs, uploaded = _sigs(run), []
    for dirpath, _dirnames, filenames in os.walk(base):
        for name in filenames:
            if name.endswith(".part") and name.startswith("."):
                continue   # a fetch in progress in another thread
            local = Path(dirpath) / name
            try:
                sig = _local_sig(local)
            except FileNotFoundError:
                continue
            if sigs.get(str(local)) == sig:
                continue
            reply = remote.write_bytes(run, remote_of(local), local.read_bytes())
            sigs[str(local)] = sig
            getattr(run, "_fetched", {})[str(local)] = (reply["size"], reply["mtime_ns"])
            uploaded.append(remote_of(local))
    return uploaded


def note_remote_write(local: Path, content: bytes, reply: dict) -> None:
    """Keep the mirror in step after a tool wrote a file straight into the container."""
    run = _run()
    local.parent.mkdir(parents=True, exist_ok=True)
    local.write_bytes(content)
    _sigs(run)[str(local)] = _local_sig(local)
    if not hasattr(run, "_fetched"):
        run._fetched = {}
    run._fetched[str(local)] = (reply["size"], reply["mtime_ns"])


# ------------------------------------------------------------------------------------------------------ resolving
def current_root() -> Path:
    if _run() is not None:
        return _mirror_base() / VIRTUAL_ROOT.lstrip("/")
    return (root_var.get() or config.WORKSPACE).resolve()


def _to_real(user_path: str, root: Path) -> Path:
    candidate = Path(user_path)
    if not candidate.is_absolute():
        return root / candidate
    text = candidate.as_posix()
    if root != config.WORKSPACE and (text == VIRTUAL_ROOT or text.startswith(VIRTUAL_ROOT + "/")):
        return root / text[len(VIRTUAL_ROOT):].lstrip("/")
    return candidate


def resolve_path(user_path: str, must_exist: bool = True, root: Path | None = None, allow_dir: bool = False,
                 materialize: bool = True) -> Path:
    """Local path for a model-supplied path. In remote mode the file is fetched from the task container first;
    a directory is fetched with its contents when `materialize` is set."""
    if not isinstance(user_path, str) or not user_path.strip():
        raise ToolError("INVALID_ARGS", "path must be a non-empty string")
    run = _run()
    if run is not None:
        remote_path = to_remote(user_path)
        stat = remote.fs(run, "stat", path=remote_path)
        local = local_of(remote_path)
        if not stat.get("exists"):
            if must_exist:
                raise ToolError("FILE_NOT_FOUND", f"not found: {user_path}")
            return local
        if stat["type"] == "dir":
            if must_exist and not allow_dir:
                raise ToolError("INVALID_ARGS", f"expected a file but got a directory: {user_path}")
            local.mkdir(parents=True, exist_ok=True)
            if materialize:
                _materialize(run, remote_path)
            return local
        if stat["type"] != "file":
            raise ToolError("INVALID_ARGS", f"not a regular file: {user_path}")
        _fetch(run, remote_path, local, (stat["size"], stat["mtime_ns"]))
        return local
    root = (root or current_root()).resolve()
    path = _to_real(user_path.strip(), root).resolve()  # resolve() follows symlinks, so links cannot escape
    if path != root and root not in path.parents:
        raise ToolError("PATH_OUTSIDE_WORKSPACE", f"path escapes the workspace: {user_path}")
    if must_exist and not path.exists():
        raise ToolError("FILE_NOT_FOUND", f"not found: {user_path}")
    if must_exist and path.is_dir() and not allow_dir:
        raise ToolError("INVALID_ARGS", f"expected a file but got a directory: {user_path}")
    return path


def resolve_dir(user_path: str) -> Path:
    path = resolve_path(user_path, must_exist=False, allow_dir=True)
    if not path.is_dir():
        raise ToolError("FILE_NOT_FOUND", f"directory not found: {user_path}")
    return path


def relative(path: Path) -> str:
    """Path as handed back to the model: workspace-relative when inside /workspace, else absolute."""
    if _run() is not None:
        remote_path = remote_of(path)
        if remote_path is None:
            return str(path)
        if remote_path == VIRTUAL_ROOT:
            return "."
        if remote_path.startswith(VIRTUAL_ROOT + "/"):
            return remote_path[len(VIRTUAL_ROOT) + 1:]
        return remote_path
    try:
        return path.resolve().relative_to(current_root()).as_posix()
    except ValueError:
        return str(path)


def output_path(out_path: str | None, stem: str, suffix: str) -> Path:
    """Destination for a derived artifact; defaults to _teb/<stem>_<id><suffix>."""
    if out_path:
        path = resolve_path(out_path, must_exist=False)
    else:
        path = current_root() / config.OUTPUT_SUBDIR / f"{stem}_{uuid.uuid4().hex[:8]}{suffix}"
    make_parents(path)
    return path


def make_parents(path: Path) -> None:
    """mkdir -p for path.parent, handing new directories inside a run root to the task user (local mode)."""
    root = current_root()
    missing = []
    parent = path.parent
    while not parent.exists():
        missing.append(parent)
        parent = parent.parent
    path.parent.mkdir(parents=True, exist_ok=True)
    for directory in missing:
        give_to_task_user(directory, root)


def give_to_task_user(path: Path, root: Path | None = None) -> None:
    """chown a server-created file inside a run root to the task user (local mode only; remote writes already run
    as the task user)."""
    if _run() is not None or root_var.get() is None or os.geteuid() != 0:
        return
    try:
        os.chown(path, TASK_UID, TASK_UID, follow_symlinks=False)
    except OSError:
        pass
