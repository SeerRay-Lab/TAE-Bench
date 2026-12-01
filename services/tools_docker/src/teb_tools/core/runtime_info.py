"""Runtime identity and read-only hardware observations; no model/backend imports."""

import csv
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import uuid


def service_identity(package_root: Path | None = None) -> dict:
    """Fingerprint packaged Python sources once at service startup, independent of Git."""
    root = package_root or Path(__file__).resolve().parents[1]
    identity = {
        "schema_version": 1,
        "instance_id": str(uuid.uuid4()),
        "started_at": datetime.now(timezone.utc).isoformat(),
        "hash_scope": "teb_tools/**/*.py at service startup; relative paths and bytes",
        "source_sha256": None,
        "source_file_count": 0,
    }
    digest = hashlib.sha256()
    try:
        paths = sorted(root.rglob("*.py"))
        for path in paths:
            digest.update(path.relative_to(root).as_posix().encode() + b"\0")
            digest.update(hashlib.sha256(path.read_bytes()).digest())
        if not paths:
            raise FileNotFoundError("no package sources")
        identity.update(source_sha256=digest.hexdigest(), source_file_count=len(paths))
    except OSError as exc:
        identity["source_error"] = type(exc).__name__
    return identity


def gpu_visibility() -> dict:
    """Query container-visible NVIDIA hardware, not CUDA usability or model placement."""
    result = {"gpu_probe": {"method": "nvidia-smi", "status": "unavailable"}, "visible_gpus": None}
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return result
    try:
        proc = subprocess.run(
            [executable, "--query-gpu=index,uuid,name", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=False, timeout=2,
        )
        if proc.returncode != 0:
            result["gpu_probe"]["status"] = "failed"
            return result
        rows = csv.reader(proc.stdout.splitlines(), skipinitialspace=True)
        devices = []
        for row in rows:
            if not row:
                continue
            if len(row) != 3 or not row[0].strip().isdigit():
                result["gpu_probe"]["status"] = "invalid_response"
                return result
            devices.append({"index": int(row[0]), "uuid": row[1].strip(), "name": row[2].strip()})
        result.update(gpu_probe={"method": "nvidia-smi", "status": "ok"}, visible_gpus=devices)
    except subprocess.TimeoutExpired:
        result["gpu_probe"]["status"] = "timeout"
    except OSError:
        result["gpu_probe"]["status"] = "failed"
    return result


def device_snapshot(requested: str, slots: dict, *, min_free_gpu_mb: int) -> dict:
    return {
        "schema_version": 1,
        "requested": requested,
        "min_free_gpu_mb": min_free_gpu_mb,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "nvidia_visible_devices": os.environ.get("NVIDIA_VISIBLE_DEVICES"),
        **gpu_visibility(),
        "model_slots": slots,
    }
