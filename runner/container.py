"""Per-run execution environment (task user `task` with passwordless sudo, internet via the egress network): a fresh task container started from the task's checkpoint image.

Flow of one run:
1. ensure_checkpoint(task): image teb-ckpt-<task>:<hash> = the base task image + the task materials in /workspace
   + the task's `setup` commands (run as the task user at build time, without network). Built once, then reused.
   Optional `env_dockerfile` (task.yaml): a per-task layer FROM the default task image, built WITH network first and
   used as the base instead (extra packages / data a source task's environment needs).
2. create(): start a container from it (no shared directory: the container is the machine the run works on) on the
   egress network (internet; containers cannot see each other there), attach it to the internal teb-exec network
   that teb-tools reaches it through, register the run with teb-tools (exec URL/token, probes, tracked roots); the container records step 0.
   During the run teb-tools moves every recorded step (step_0 at registration, step_N after each tool call) out of
   the container into logs/runs/<run_id>/snapshots/ before the result goes back to the model: the task user has
   passwordless sudo, so past states kept in the container would let a run read back or restore earlier files.
3. close(): take the final snapshot (files + probes) in the container, then export with `docker cp`:
   /workspace -> <archive>; <archive>/../snapshots = the steps pulled by teb-tools + what is left in /var/teb/snap
   (the final snapshot and any step whose pull failed, see logs/runs/<run_id>/snapshot_pull.jsonl); then remove the
   container.
"""

import hashlib
import json
import os
import secrets
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from runner import config
from runner.taskspec import EMPTY_DIR_MARKER
from runner.policy import run_policy

# The container name is the task container's DNS name on teb-exec (exec_url), so it must fit in one DNS label.
MAX_CONTAINER_NAME = 63


def container_name(run_id: str) -> str:
    return f"teb-task-{run_id}"


def _docker(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["docker", *args], capture_output=True, text=True, check=check)


def tools_request(path: str, payload: dict | None = None, run_id: str | None = None, timeout: float = 900) -> dict:
    """Call the teb-tools server (JSON in, JSON out). Proxies are bypassed: it listens on localhost."""
    headers = {"Content-Type": "application/json"}
    if run_id:
        headers["X-TEB-Run-Id"] = run_id
    data = json.dumps(payload).encode() if payload is not None else None
    request = urllib.request.Request(config.TOOLS_URL + path, data=data, headers=headers,
                                     method="POST" if data is not None else "GET")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=timeout) as reply:
            return json.loads(reply.read())
    except urllib.error.HTTPError as exc:
        return json.loads(exc.read() or b"{}")


def _materials_digest(materials: Path) -> str:
    digest = hashlib.sha256()
    if materials.exists():
        for path in sorted(p for p in materials.rglob("*") if p.is_file()):
            digest.update(path.relative_to(materials).as_posix().encode())
            digest.update(str(path.stat().st_mode & 0o111).encode())
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _ensure_egress_network() -> None:
    name = config.TASK_EGRESS_NETWORK
    if name and _docker("network", "inspect", name, check=False).returncode != 0:
        _docker("network", "create", "--driver", "bridge", "-o", "com.docker.network.bridge.enable_icc=false", name,
                check=False)


PROXY_VARS = ("http_proxy", "https_proxy", "no_proxy", "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY")


def ensure_env_image(task, dockerfile: str) -> str:
    """Per-task environment layer: `env_dockerfile` (relative to the task dir, must start FROM the default task image)
    built WITH network on the host network (so the host proxy works), context = its directory. Cached by the content
    of that directory; the offline checkpoint (materials + setup) is built on top of it."""
    path = task.materials_dir.parent / dockerfile
    first = next((l.split() for l in path.read_text().splitlines() if l.strip() and not l.lstrip().startswith("#")), [])
    if first[:2] != ["FROM", config.TASK_IMAGE]:
        raise RuntimeError(f"{task.task_id}: {dockerfile} must start with 'FROM {config.TASK_IMAGE}'")
    base_id = _docker("image", "inspect", config.TASK_IMAGE, "--format", "{{.Id}}").stdout.strip()
    key = hashlib.sha256(json.dumps([base_id, path.name, _materials_digest(path.parent)]).encode()).hexdigest()
    tag = f"teb-env-{task.task_id.replace('_', '-').lower()}:{key[:12]}"
    if _docker("image", "inspect", tag, check=False).returncode == 0:
        return tag
    values = {v: os.environ[v] for v in PROXY_VARS if os.environ.get(v)}
    if os.environ.get("TEB_BUILD_PROXY"):
        values.update({v: os.environ["TEB_BUILD_PROXY"] for v in
                       ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY")})
    proxy = [a for name, value in values.items() for a in ("--build-arg", f"{name}={value}")]
    build = _docker("build", "--network", "host", *proxy, "-q", "-t", tag, "-f", str(path), str(path.parent),
                    check=False)
    if build.returncode != 0:
        raise RuntimeError(f"environment build failed for {task.task_id}: {build.stderr[-2000:]}")
    return tag


def ensure_checkpoint(task) -> str:
    """Image with this task's initial machine state; rebuilt only when the base image, materials or setup change."""
    setup = list(task.meta.get("setup") or [])
    task_image = task.meta.get("task_image") or config.TASK_IMAGE
    if task.meta.get("env_dockerfile"):
        task_image = ensure_env_image(task, task.meta["env_dockerfile"])
    base_id = _docker("image", "inspect", task_image, "--format", "{{.Id}}").stdout.strip()
    key = hashlib.sha256(json.dumps([base_id, _materials_digest(task.materials_dir), setup]).encode()).hexdigest()
    tag = f"teb-ckpt-{task.task_id.replace('_', '-').lower()}:{key[:12]}"
    if _docker("image", "inspect", tag, check=False).returncode == 0:
        return tag
    with tempfile.TemporaryDirectory(prefix="teb-ckpt-") as tmp:
        ctx = Path(tmp)
        if task.materials_dir.exists():
            shutil.copytree(task.materials_dir, ctx / "materials")
            for marker in (ctx / "materials").rglob(EMPTY_DIR_MARKER):  # keep the directory, drop the placeholder
                marker.unlink()
        else:
            (ctx / "materials").mkdir()
        lines = [f"FROM {task_image}",
                 "COPY --chown=1001:1001 materials/ /workspace/",
                 "RUN chown 1001:1001 /workspace",
                 "USER task"]
        lines += [f"RUN {json.dumps(['/bin/bash', '-c', cmd])}" for cmd in setup]
        lines += ["USER root"]
        (ctx / "Dockerfile").write_text("\n".join(lines) + "\n")
        build = _docker("build", "--network", "none", "-q", "-t", tag, str(ctx), check=False)
        if build.returncode != 0:
            raise RuntimeError(f"checkpoint build failed for {task.task_id}: {build.stderr[-2000:]}")
    return tag


@dataclass
class TaskEnvironment:
    run_id: str
    container: str
    token: str
    image: str = ""
    image_id: str | None = None
    health_before: dict = field(default_factory=dict)

    @classmethod
    def create(cls, run_id: str, task, max_steps: int | None, policy: dict | None = None) -> "TaskEnvironment":
        policy = policy or run_policy(task)
        container = container_name(run_id)
        if len(container) > MAX_CONTAINER_NAME:
            raise ValueError(f"run id too long: container name {container!r} has {len(container)} characters, "
                             f"the limit is {MAX_CONTAINER_NAME} (a DNS label); use a shorter run id")
        health = tools_request("/health", timeout=10)
        if not {"allowed_tools_v1", "run_close_settled_v1", "snapshot_pull_v1"}.issubset(health.get("protocol_features", [])):
            raise RuntimeError("teb-tools is older than this runner; rebuild/recreate it before running (see docs/quickstart.md)")
        net = json.loads(_docker("network", "inspect", config.TASK_NETWORK).stdout)[0]
        if not net.get("Internal"):
            raise RuntimeError(f"{config.TASK_NETWORK} must be an internal Docker network")
        if _docker("container", "inspect", container, check=False).returncode == 0:
            raise ValueError(f"Container {container} already exists; choose a fresh run id")
        online = policy["name"] == "online"
        if online and not config.TASK_EGRESS_NETWORK:
            raise ValueError("online protocol requires TEB_TASK_EGRESS_NETWORK")
        image = ensure_checkpoint(task)
        token = secrets.token_hex(16)
        if online:
            _ensure_egress_network()
        env = cls(run_id=run_id, container=container, token=token, image=image, health_before=health)
        # --init: tini as PID 1 reaps orphaned background processes (exec_server does not), so `nohup cmd &` + `kill -0 $PID`
        # polling sees the job end instead of a <defunct> zombie that looks alive forever.
        try:
            _docker("run", "-d", "--init", "--name", container, "--hostname", "task", "--label", f"teb.run={run_id}",
                    "--network", config.TASK_EGRESS_NETWORK if online else config.TASK_NETWORK,
                    "--cpus", config.TASK_CPUS, "--memory", config.TASK_MEMORY, "--pids-limit", config.TASK_PIDS,
                    "-e", f"TEB_EXEC_TOKEN={token}", image)
            env.image_id = _docker("inspect", container, "--format", "{{.Image}}").stdout.strip()
            if online:
                _docker("network", "connect", config.TASK_NETWORK, container)
            env._wait_ready()
            reply = tools_request("/v1/runs", {
                "run_id": run_id, "root": f"runs/{run_id}", "exec_url": f"http://{container}:8000", "exec_token": token,
                "max_steps": max_steps, "answer_schema": task.answer_schema,
                "allowed_tools": policy["allowed_tools"], "protocol": policy,
                "probes": task.meta.get("probes") or {}, "track_roots": task.meta.get("track_roots")})
            if not reply.get("ok") or reply.get("run", {}).get("allowed_tools") != policy["allowed_tools"]:
                raise RuntimeError(f"run registration did not acknowledge the tool policy: {reply}")
            # Building a checkpoint can take minutes; record the service at execution start.
            env.health_before = tools_request("/health", timeout=10)
            if "run_close_settled_v1" not in env.health_before.get("protocol_features", []):
                raise RuntimeError("Tool service changed during task initialization; retry setup explicitly")
        except Exception:
            try:
                env.destroy()
            except Exception:
                pass
            raise
        return env

    def _wait_ready(self, timeout: float = 30) -> None:
        probe = "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"
        deadline = time.time() + timeout
        while time.time() < deadline:
            if _docker("exec", self.container, "python3", "-c", probe, check=False).returncode == 0:
                return
            time.sleep(0.5)
        raise RuntimeError(f"task container {self.container} did not become ready")

    def _final_snapshot(self) -> None:
        script = ("import json, os, urllib.request; r = urllib.request.Request('http://127.0.0.1:8000/snapshot', "
                  "data=json.dumps({'step': 'final'}).encode(), headers={'X-TEB-Exec-Token': os.environ['T']}); "
                  "urllib.request.urlopen(r, timeout=300).read()")
        _docker("exec", "-e", f"T={self.token}", self.container, "python3", "-c", script)

    def close(self, archive_to: Path, *, strict: bool = True) -> dict:
        """Attempt each export independently; a partially copied directory is never marked complete.

        The runner uses strict=False to score available inputs. Reference replays keep the
        default strict behavior, so an incomplete archive cannot silently pass validation.
        """
        state, archive, errors = {}, {}, {}

        def attempt(name, action):
            try:
                value = action()
                archive[name] = True
                return value
            except Exception as exc:
                archive[name] = False
                # CalledProcessError contains the exec token in its command arguments.
                errors[name] = type(exc).__name__

        def close_run():
            reply = tools_request(f"/v1/runs/{self.run_id}/close", {})
            state.update({key: reply[key] for key in
                          ("finished", "steps", "settled", "in_flight", "dispatch_errors", "close_error") if key in reply})
            if not reply.get("finished") or reply.get("settled") is not True:
                raise RuntimeError("Tool server did not acknowledge settled run closure")
            return reply

        def copy_tree(source, target):
            target.mkdir(parents=True, exist_ok=False)
            _docker("cp", f"{self.container}:{source}/.", str(target))

        def copy_snapshots(target):
            """Steps teb-tools pulled out during the run (trusted: they left the container right after recording),
            plus from the container only what was never pulled: step_final and steps whose pull failed. A container
            copy of an already pulled step is ignored: the model is root in there and could have planted it."""
            log_dir = config.SERVER_LOGS / "runs" / self.run_id
            pull_log = log_dir / "snapshot_pull.jsonl"
            if not pull_log.exists():   # teb-tools always pulls step_0 at registration
                raise RuntimeError("no snapshot pull log: teb-tools logs are not visible at TEB_SERVER_LOGS")
            entries = [json.loads(line) for line in pull_log.read_text().splitlines() if line.strip()]
            pulled_ok = {f"step_{e.get('step')}" for e in entries if e.get("ok")}
            failed = sorted({e.get("step") for e in entries if not e.get("ok")} - {e.get("step") for e in entries if e.get("ok")},
                            key=str)
            target.mkdir(parents=True, exist_ok=False)
            staging = target.parent / f".{target.name}.container"
            staging.mkdir()
            try:
                _docker("cp", f"{self.container}:/var/teb/snap/.", str(staging))   # nothing moved before this succeeds
                pulled_dir = log_dir / "snapshots"
                lost = sorted(n for n in pulled_ok if not (pulled_dir / n).is_dir())
                if lost:
                    raise RuntimeError(f"pulled snapshot steps missing from {pulled_dir}: {lost[:10]}")
                for name in sorted(pulled_ok):
                    shutil.move(str(pulled_dir / name), str(target / name))
                ignored = []
                for step in sorted(staging.iterdir()):
                    if not (step.is_dir() and step.name.startswith("step_")):
                        continue                                   # e.g. an interrupted pull's .pull_* archive
                    if step.name in pulled_ok:
                        ignored.append(step.name)
                        continue
                    shutil.move(str(step), str(target / step.name))
            finally:
                shutil.rmtree(staging, ignore_errors=True)
            recorded = {p.name for p in target.iterdir()}
            steps = state.get("steps")
            missing = [n for n in range(int(steps) + 1) if f"step_{n}" not in recorded] if isinstance(steps, int) else []
            state["snapshot_pull"] = {"pulled": len(pulled_ok), "failed": len(failed), "failed_steps": failed[:50],
                                      "container_copies_ignored": ignored[:50], "missing_steps": missing[:50]}

        try:
            attempt("run_closed", close_run)
            attempt("final_snapshot", self._final_snapshot)
            attempt("final", lambda: copy_tree("/workspace", archive_to))
            attempt("snapshots", lambda: copy_snapshots(archive_to.parent / "snapshots"))
        finally:
            attempt("container_removed", self.destroy)
        state.update(archive=archive, archive_errors=errors)
        if strict and errors:
            raise RuntimeError(f"Incomplete run archive: {errors}")
        return state

    def destroy(self) -> None:
        reply = _docker("rm", "-f", self.container, check=False)
        if reply.returncode != 0:
            raise RuntimeError("Task container removal failed")


def cleanup_stale() -> list[str]:
    """Remove task containers left behind by interrupted runs."""
    names = _docker("ps", "-aq", "--filter", "label=teb.run", "--format", "{{.Names}}", check=False).stdout.split()
    for name in names:
        _docker("rm", "-f", name, check=False)
    return names
