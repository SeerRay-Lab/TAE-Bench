"""Per-step workspace snapshots, so evidence checks can look at the environment state after any step.

Remote mode (runs with a task container): the container's exec_server records the state itself (all tracked roots,
plus probe outputs) under /var/teb/snap/step_<N>/, and pull() moves that step out of the container at once (before
the tool result goes back to the model) into logs/runs/<run_id>/snapshots/. The model's task user has passwordless
sudo, so anything kept in the container is readable by it; keeping no past steps there means a run cannot read back
or restore earlier states of its files through the harness. The runner merges these pulled steps with whatever is
still in the container (the final snapshot, or a step whose pull failed) when it archives the run. The rest of the
code below is the local mode used by runs without a container.

logs/runs/<run_id>/snapshots/
    step_0/...              every file of the run workspace at registration (the initial state)
    step_<N>/...            files created or changed by step N (only steps that changed something)
    step_<N>/_manifest.json {"changed": [...], "deleted": [...]}

A file's state after step N is its copy in the latest step_<k> (k <= N) that contains it, unless a later
manifest up to N lists it as deleted. Snapshots live under logs/, never in the workspace the model sees.
The protocol's own output folder (_teb/) is not tracked. Snapshot failures never fail a tool call.
"""

import base64
import hashlib
import json
import re
import shutil
import tarfile
import threading
import time
from pathlib import Path

from teb_tools.core import config, remote
from teb_tools.core.trajectory import run_log_dir

MAX_FILE_BYTES = 64 * 1024 * 1024
REMOTE_SNAP_DIR = "/var/teb/snap"           # services/exec_docker/exec_server.py SNAP_DIR (root-only, 0700 parent)
PULL_CHUNK = 4 * 1024 * 1024                # raw bytes per /exec read: base64 stays under exec_server's 8 MiB cap
MAX_PULL_BYTES = 16 * 1024 ** 3            # per step, compressed and unpacked (a legitimate step is far smaller)
MAX_PULL_MEMBERS = 500_000
_PULL_LOG_LOCK = threading.Lock()


def _scan(root: Path) -> dict[str, tuple[int, int]]:
    files = {}
    for path in root.rglob("*"):
        rel = path.relative_to(root)
        if rel.parts[0] == config.OUTPUT_SUBDIR or not path.is_file() or path.is_symlink():
            continue
        stat = path.stat()
        files[rel.as_posix()] = (stat.st_size, stat.st_mtime_ns)
    return files


def _copy(root: Path, rels: list[str], dest: Path) -> list[str]:
    skipped = []
    for rel in rels:
        src = root / rel
        if src.stat().st_size > MAX_FILE_BYTES:
            skipped.append(rel)
            continue
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest / rel)
    return skipped


def start(run) -> None:
    try:
        index = _scan(run.root)
        dest = run_log_dir(run.run_id) / "snapshots" / "step_0"
        shutil.rmtree(dest.parent, ignore_errors=True)
        dest.mkdir(parents=True)
        skipped = _copy(run.root, sorted(index), dest)
        (dest / "_manifest.json").write_text(json.dumps({"changed": sorted(index), "deleted": [],
                                                          "too_large": skipped}, indent=1))
        run.snapshot_index = index
    except OSError:
        run.snapshot_index = None


def after_step(run, step: int) -> None:
    if run.exec_url and run.registered:   # remote mode: the task container records its own state
        try:
            remote.call(run, "/snapshot", {"step": step})
        except Exception:  # noqa: BLE001 - a snapshot failure must not fail the tool call
            pass
        pull(run, step)
        return
    if run.root is None or run.snapshot_index is None:
        return
    try:
        now = _scan(run.root)
        changed = sorted(rel for rel, sig in now.items() if run.snapshot_index.get(rel) != sig)
        deleted = sorted(rel for rel in run.snapshot_index if rel not in now)
        if changed or deleted:
            dest = run_log_dir(run.run_id) / "snapshots" / f"step_{step}"
            dest.mkdir(parents=True, exist_ok=True)
            skipped = _copy(run.root, changed, dest)
            (dest / "_manifest.json").write_text(json.dumps({"changed": changed, "deleted": deleted,
                                                              "too_large": skipped}, indent=1))
        run.snapshot_index = now
    except OSError:
        pass


# ---- remote mode: move each recorded step out of the task container ------------------------------------------------

def _sh(run, command: str, timeout_ms: int = 300_000) -> str:
    """One root command in the task container (exec_server runs it as the task user; sudo -n makes it root)."""
    reply = remote.call(run, "/exec", {"mode": "shell", "command": command, "timeout_ms": timeout_ms},
                        timeout=timeout_ms / 1000 + 30)
    if reply.get("exit_code") != 0:
        raise RuntimeError(f"exit code {reply.get('exit_code')}" + (" (timed out)" if reply.get("timed_out") else ""))
    return reply.get("output") or ""


def _field(output: str, key: str) -> str:
    match = re.search(rf"^{key}=(\S*)$", output, re.M)
    if not match:
        raise RuntimeError(f"no {key} in reply")
    return match.group(1)


def _member_filter(name: str):
    """Snapshots hold only regular files and directories under <name>/ (exec_server skips symlinks). Keep permission
    bits as recorded (rules may read them) but no setuid/setgid/sticky bits and no ownership on the host."""
    def keep(member: tarfile.TarInfo, _dest: str) -> tarfile.TarInfo:
        parts = Path(member.name).parts
        if (not (member.isreg() or member.isdir()) or member.name.startswith("/") or not parts or parts[0] != name
                or any(p in ("..", "") for p in parts)):
            raise tarfile.FilterError(member)
        return member.replace(mode=member.mode & 0o777, uid=None, gid=None, uname=None, gname=None, deep=False)
    return keep


def _install(archive: Path, dest_root: Path, name: str) -> None:
    """Unpack <name>/ from a tar written in the container (untrusted: the model has root there) into dest_root."""
    partial = dest_root / f".{name}.partial"
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)
    with tarfile.open(archive, "r:*") as tar:
        members, total = [], 0
        for member in tar:   # stream: bound the member count and unpacked size before extracting anything
            members.append(member)
            total += member.size if member.isreg() else 0
            if len(members) > MAX_PULL_MEMBERS or total > MAX_PULL_BYTES:
                raise RuntimeError("step archive too large")
        if not members:
            raise RuntimeError("empty step archive")
        tar.extractall(partial, members=members, filter=_member_filter(name))
    if not (partial / name).is_dir():
        raise RuntimeError("archive lacks the step directory")
    final = dest_root / name
    shutil.rmtree(final, ignore_errors=True)
    (partial / name).rename(final)
    shutil.rmtree(partial, ignore_errors=True)


def _log_pull(run, entry: dict) -> None:
    with _PULL_LOG_LOCK:
        with (run_log_dir(run.run_id) / "snapshot_pull.jsonl").open("a") as fh:
            fh.write(json.dumps(entry) + "\n")


def pull(run, step) -> bool:
    """Move /var/teb/snap/step_<step> from the task container to logs/runs/<run_id>/snapshots/step_<step>.

    The container copy is deleted only after the transferred archive matched its size and sha256 and was unpacked.
    On failure the step stays in the container (exported by the runner as before) and the failure is logged in
    logs/runs/<run_id>/snapshot_pull.jsonl. Never raises: a snapshot problem must not fail the tool call.
    """
    name = f"step_{step}"
    started = time.perf_counter()
    if not re.fullmatch(r"step_(\d+|final)", name):
        return False
    dest_root = run_log_dir(run.run_id) / "snapshots"
    remote_tar = f"{REMOTE_SNAP_DIR}/.pull_{name}.tgz"   # inside SNAP_DIR: never scanned as tracked state
    local_tar = dest_root / f".pull_{name}.tgz"
    try:
        dest_root.mkdir(parents=True, exist_ok=True)
        head = _sh(run, (
            f"sudo -n bash -c 'set -o pipefail; cd {REMOTE_SNAP_DIR} && test -d {name} && "
            f"tar --format=pax -cf - {name} | gzip -1 > {remote_tar} && "
            f"echo TEB_SIZE=$(stat -c %s {remote_tar}) && echo TEB_SHA=$(sha256sum {remote_tar} | cut -c1-64) && "
            f"if [ $(stat -c %s {remote_tar}) -le {PULL_CHUNK} ]; then echo TEB_B64=$(base64 -w0 {remote_tar}); fi' "
            f"2>/dev/null"))
        size, sha = int(_field(head, "TEB_SIZE")), _field(head, "TEB_SHA")
        if size > MAX_PULL_BYTES:
            raise RuntimeError(f"step archive too large ({size} bytes)")
        digest = hashlib.sha256()
        with local_tar.open("wb") as fh:
            if size <= PULL_CHUNK:
                data = base64.b64decode(_field(head, "TEB_B64"))
                fh.write(data)
                digest.update(data)
            else:
                for k in range((size + PULL_CHUNK - 1) // PULL_CHUNK):
                    out = _sh(run, f"sudo -n dd if={remote_tar} bs={PULL_CHUNK} skip={k} count=1 iflag=fullblock "
                                   f"status=none 2>/dev/null | base64 -w0; echo")
                    data = base64.b64decode(out.strip())
                    fh.write(data)
                    digest.update(data)
        if local_tar.stat().st_size != size or digest.hexdigest() != sha:
            raise RuntimeError("transfer does not match the container archive")
        _install(local_tar, dest_root, name)
        _sh(run, f"sudo -n rm -rf {REMOTE_SNAP_DIR}/{name} {remote_tar} 2>/dev/null")
        _log_pull(run, {"step": step, "ok": True, "bytes": size,
                        "ms": round((time.perf_counter() - started) * 1000, 1)})
        return True
    except Exception as exc:  # noqa: BLE001
        try:
            _sh(run, f"sudo -n rm -f {remote_tar} 2>/dev/null", timeout_ms=30_000)
        except Exception:  # noqa: BLE001
            pass
        try:
            _log_pull(run, {"step": step, "ok": False, "error": f"{type(exc).__name__}: {exc}"[:300]})
        except OSError:
            pass
        return False
    finally:
        local_tar.unlink(missing_ok=True)
