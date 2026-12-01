"""Read-only, profile-specific prerequisite checks; offline unless --live is explicit."""
from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

ROOT = Path(__file__).resolve().parents[1]
HOST_MODULES = {
    "yaml": "PyYAML", "numpy": "numpy", "pandas": "pandas", "scipy": "scipy",
    "openpyxl": "openpyxl", "PIL": "Pillow", "cv2": "opencv-python-headless",
    "tqdm": "tqdm", "docx": "python-docx", "pypdf": "pypdf",
}
SUITES = ("teb191",)


def _settings(root: Path, environ: dict[str, str]) -> dict[str, str]:
    """Match runner dotenv precedence without changing process state or printing values."""
    settings = {}
    path = root / ".env"
    if path.is_file():
        for raw in path.read_text().splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            settings[key.strip()] = value.strip().strip('"').strip("'")
    settings.update(environ)
    return settings


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("health endpoint redirects are not allowed")


def _health(url: str) -> dict:
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"} or parts.hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("--live only checks a loopback TEB_TOOLS_URL")
    if parts.username or parts.password or parts.query or parts.fragment:
        raise ValueError("health URL must not contain credentials, a query or a fragment")
    opener = build_opener(ProxyHandler({}), _NoRedirect())
    with opener.open(Request(url.rstrip("/") + "/health"), timeout=5) as response:
        return json.loads(response.read(65536))


def _host_gpu_count() -> int | None:
    """Observe NVIDIA hardware without importing torch or allocating GPU memory."""
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return None
    try:
        result = subprocess.run([executable, "--query-gpu=uuid", "--format=csv,noheader"],
                                capture_output=True, text=True, timeout=2, check=False)
        if result.returncode == 0:
            return len([line for line in result.stdout.splitlines() if line.strip()])
    except (OSError, subprocess.TimeoutExpired):
        pass
    return None


def _device_checks(health: dict, host_gpus: int | None, configured: str | None) -> list[dict]:
    """Keep requested device, hardware visibility and observed placement distinct."""
    checks = []

    def add(name, status, detail):
        checks.append({"name": name, "status": status, "detail": detail})

    device = health.get("device")
    if not isinstance(device, dict):
        add("tool-device", "warn", "Service does not report device observations; rebuild/restart it for device diagnostics")
        return checks
    requested = device.get("requested")
    slots = device.get("model_slots", {})
    slots = slots if isinstance(slots, dict) else {}
    loaded = {name: slot for name, slot in slots.items()
              if isinstance(slot, dict) and slot.get("state") == "loaded"}
    cpu = sorted(name for name, slot in loaded.items()
                 if slot.get("backend") == "torch" and slot.get("device") == "cpu")
    cuda = sorted(name for name, slot in loaded.items()
                  if slot.get("backend") == "torch" and str(slot.get("device", "")).startswith("cuda"))
    unknown = sorted(name for name, slot in loaded.items() if slot.get("device") is None)
    add("tool-model-devices", "warn" if unknown else "pass",
        f"Loaded slots: {len(loaded)}; observed torch CPU: {', '.join(cpu) or 'none'}; "
        f"observed torch CUDA: {', '.join(cuda) or 'none'}; unknown device: {', '.join(unknown) or 'none'}. "
        "Unloaded slots are not tested or initialised by doctor.")
    explicit_cuda = isinstance(requested, str) and requested.startswith("cuda")
    probe = device.get("gpu_probe", {})
    visible = device.get("visible_gpus")
    masked = device.get("cuda_visible_devices") in {"", "-1"}
    no_devices = isinstance(probe, dict) and probe.get("status") == "ok" and visible == []
    if configured and configured.startswith("cuda") and requested == "cpu":
        add("tool-device", "fail", "Host TEB_DEVICE requests CUDA but the running service requests CPU; check the GPU overlay and restart explicitly")
    elif explicit_cuda and (masked or no_devices):
        add("tool-device", "fail", "Service requests CUDA but no GPU is exposed to CUDA; check the GPU overlay and visibility settings")
    elif explicit_cuda and cpu:
        add("tool-device", "fail", "Service requests CUDA but loaded torch slots fell back to CPU: " + ", ".join(cpu) +
            ". Check CUDA support and free memory before comparing runs.")
    elif requested == "cpu" and host_gpus:
        add("tool-device", "warn", "Host has NVIDIA GPU hardware but the service requests CPU. CPU is the default; use docker-compose.gpu.yml if GPU execution is intended.")
    elif explicit_cuda and not cuda:
        add("tool-device", "warn", "Service requests CUDA; actual CUDA model placement is unverified until a slot loads. NVIDIA visibility alone does not prove CUDA usability.")
    elif requested in {"cpu", "auto"} or explicit_cuda:
        add("tool-device", "pass", f"Service requested device: {requested}; loaded model placement is reported separately")
    else:
        add("tool-device", "warn", "Service requested device is unknown or invalid")
    return checks


def diagnose(root: Path = ROOT, *, profile: str = "data", live: bool = False,
             environ: dict[str, str] | None = None) -> dict:
    """Return diagnostics without installing packages or changing repository/runtime state."""
    settings = _settings(root, dict(os.environ) if environ is None else environ)
    checks = []

    def add(name: str, status: str, detail: str) -> None:
        checks.append({"name": name, "status": status, "detail": detail})

    add("python", "pass" if sys.version_info >= (3, 10) else "fail", sys.version.split()[0] + "; requires 3.10+")
    modules = {"yaml": "PyYAML"} if profile == "data" else dict(HOST_MODULES)
    for module, package in modules.items():
        try:
            present = importlib.util.find_spec(module) is not None
        except (ImportError, ValueError):
            present = False
        try:
            version = importlib.metadata.version(package) if present else ""
        except importlib.metadata.PackageNotFoundError:
            version = "available (distribution metadata unavailable)"
        add("python:" + package, "pass" if present else "fail",
            version if present else "Missing; run bash scripts/setup.sh")

    for suite in SUITES:
        path = root / "benchmark" / "suites" / (suite + ".json")
        try:
            data = json.loads(path.read_text())
            tasks = data["tasks"]
            if not isinstance(tasks, list) or not tasks:
                raise ValueError("empty or invalid tasks list")
            keys = [task["key"] for task in tasks]
            if len(keys) != len(set(keys)):
                raise ValueError("duplicate task keys")
            for key in keys:
                directory = (root / "benchmark" / key).resolve()
                directory.relative_to((root / "benchmark").resolve())
                if not (directory / "task.yaml").is_file():
                    raise ValueError("missing task.yaml: " + key)
            add("suite:" + suite, "pass", f"{len(keys)} task paths resolve")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            # Manifest data is public, but avoid dumping exception text from arbitrary config files.
            add("suite:" + suite, "fail", f"Missing or invalid {path.relative_to(root)} ({type(exc).__name__})")

    if profile == "run":
        add("platform", "pass" if sys.platform.startswith("linux") else "fail", "Model runs require a Linux Docker host")
        add("architecture", "pass" if platform.machine().lower() in {"x86_64", "amd64"} else "fail",
            "teb191 includes Python 3.12 x86_64-only task wheels; ARM is not supported by this release")
        for executable in ("docker", "node", "npx"):
            available = shutil.which(executable)
            add(executable, "pass" if available else "fail", available or "Install " + executable + "; see docs/environment.md")
        config_home = Path(settings.get("TEB_OPENCODE_CONFIG_HOME", str(Path.home() / ".config"))).expanduser()
        provider_file = config_home / "opencode/opencode.json"
        if provider_file.is_file():
            add("model-config", "pass", "opencode/opencode.json exists; provider credentials and model access are not tested")
        else:
            add("model-config", "fail", "Missing opencode/opencode.json under the configured root; see docs/quickstart.md")
        weights = root / "services/models/manifest.json"
        add("tool-weights", "pass" if weights.is_file() else "warn",
            "Local model manifest exists; files not verified" if weights.is_file() else
            "No local model manifest; model-based tools need the explicit download step in docs/quickstart.md")

    if live:
        if profile != "run":
            add("live", "warn", "Live checks only apply to --profile run")
        else:
            for name, command in (
                ("docker-daemon", ["docker", "info", "--format", "{{.ServerVersion}}"]),
                ("compose", ["docker", "compose", "version", "--short"]),
                ("task-image", ["docker", "image", "inspect", settings.get("TEB_TASK_IMAGE", "teb-task:0.3"), "--format", "{{.Id}}"]),
            ):
                try:
                    result = subprocess.run(command, capture_output=True, text=True, timeout=8, check=False)
                    add(name, "pass" if result.returncode == 0 else "fail",
                        "Read-only query succeeded" if result.returncode == 0 else "Query failed; check Docker permissions and build instructions")
                except (OSError, subprocess.TimeoutExpired):
                    add(name, "fail", "Read-only query unavailable or timed out")
            try:
                health = _health(settings.get("TEB_TOOLS_URL", "http://127.0.0.1:8765"))
                ok = isinstance(health, dict) and health.get("status") == "ok"
                add("tool-health", "pass" if ok else "fail", "Local /health returned " + ("ok" if ok else "an unexpected status"))
                features = health.get("protocol_features") if isinstance(health, dict) else None
                required_features = {"allowed_tools_v1", "run_close_settled_v1", "snapshot_pull_v1"}
                compatible = ok and isinstance(features, list) and required_features.issubset(features)
                add("tool-protocol", "pass" if compatible else "fail",
                    "Service supports allowed_tools_v1, run_close_settled_v1 and snapshot_pull_v1" if compatible else
                    "Service lacks required allowlist/settled-close/snapshot-pull capabilities; rebuild/restart teb-tools before running")
                if ok:
                    host_gpus = _host_gpu_count()
                    add("host-gpu", "pass" if host_gpus is not None else "warn",
                        f"NVIDIA hardware query: {host_gpus} GPU(s)" if host_gpus is not None else
                        "NVIDIA hardware visibility unknown; nvidia-smi is unavailable or its read-only query failed")
                    checks.extend(_device_checks(health, host_gpus, settings.get("TEB_DEVICE")))
                    identity = health.get("service_identity")
                    identified = isinstance(identity, dict) and bool(identity.get("source_sha256"))
                    add("tool-identity", "pass" if identified else "warn",
                        "Service reports its startup Python source hash and instance identity" if identified else
                        "Service source identity unavailable; rebuild/restart it for reproducible run snapshots")
            except Exception as exc:
                add("tool-health", "fail", "Local /health unavailable or invalid (" + type(exc).__name__ + ")")
    else:
        add("offline", "pass", "No Docker command, HTTP request, package install or model call performed")
    return {"profile": profile, "mode": "live" if live else "offline",
            "ok": not any(c["status"] == "fail" for c in checks), "checks": checks}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("data", "run"), default="data")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true", help="Static local checks only (default)")
    mode.add_argument("--live", action="store_true", help="Also query local Docker, NVIDIA visibility and loopback /health, read-only")
    parser.add_argument("--json", action="store_true", help="Print machine-readable diagnostics")
    args = parser.parse_args(argv)
    report = diagnose(profile=args.profile, live=args.live)
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(f"TAE-Bench doctor: {report['profile']} / {report['mode']}")
        for check in report["checks"]:
            print(f"{check['status'].upper():4}  {check['name']}: {check['detail']}")
        print("Prerequisite checks passed." if report["ok"] else "Missing prerequisites; see FAIL entries above.")
        print("This does not certify task correctness, full replay, provider access or model-weight completeness.")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
