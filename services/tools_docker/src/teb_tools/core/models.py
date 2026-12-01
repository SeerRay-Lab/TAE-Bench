"""Lazy model loading with device selection and pinned Hugging Face snapshots."""

import json
import threading
from pathlib import Path
from typing import Any, Callable

from teb_tools.core import config
from teb_tools.core.errors import ToolError

# Pinned model revisions. download_models.py resolves "main" once and writes models/manifest.json;
# afterwards loading always uses the recorded commit so results stay reproducible.
MODEL_REPOS = {
    "object_detect": "IDEA-Research/grounding-dino-base",
    "chart_extract": "google/deplot",
    "asr": "openai/whisper-large-v3-turbo",
    "rag_search": "BAAI/bge-m3",
    "text_typos": "shibing624/macbert4csc-base-chinese",
}

MANIFEST = config.MODEL_DIR / "manifest.json"
_SLOTS: dict[str, "ModelSlot"] = {}
_SLOTS_LOCK = threading.Lock()


def manifest() -> dict:
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text())
    return {}


def snapshot_path(repo_id: str) -> Path:
    """Local directory of the pinned snapshot recorded by download_models.py (never downloads)."""
    entry = manifest().get(repo_id, {})
    path = Path(entry["path"]) if entry.get("path") else None
    if path is None or not (path / "config.json").exists():
        raise ToolError("TOOL_FAILED", f"model {repo_id} is not downloaded; run download_models.py")
    return path


def pick_device(min_free_mb: int | None = None) -> str:
    wanted = config.DEVICE
    if wanted == "cpu":
        return "cpu"
    try:
        import torch
    except ImportError:
        return "cpu"
    if not torch.cuda.is_available():
        return "cpu"
    if wanted.startswith("cuda:"):
        return wanted
    need = (min_free_mb or config.MIN_FREE_GPU_MB) * 1024 * 1024
    best, best_free = None, 0
    for index in range(torch.cuda.device_count()):
        free, _ = torch.cuda.mem_get_info(index)
        if free > best_free:
            best, best_free = index, free
    if best is None or best_free < need:
        return "cpu"
    return f"cuda:{best}"


class ModelSlot:
    """Load once on first use; serialise inference because GPU models are not re-entrant."""

    def __init__(self, loader: Callable[[], Any], *, name: str | None = None,
                 backend: str = "unknown", describe: Callable[[Any], dict] | None = None):
        self._loader = loader
        self._describe = describe
        self._value = None
        self._load_lock = threading.Lock()
        self._status_lock = threading.Lock()
        self._status = {"state": "unloaded", "backend": backend, "device": None}
        self.run_lock = threading.Lock()
        if name is not None:
            with _SLOTS_LOCK:
                _SLOTS[name] = self

    def get(self) -> Any:
        if self._value is None:
            with self._load_lock:
                if self._value is None:
                    with self._status_lock:
                        self._status.update(state="loading", device=None)
                        self._status.pop("load_error", None)
                    try:
                        value = self._loader()
                    except Exception as exc:
                        with self._status_lock:
                            self._status.update(state="load_failed", load_error=type(exc).__name__)
                        raise
                    details = {}
                    try:
                        if self._describe is not None:
                            details = self._describe(value)
                            # Observability must neither break model loading nor emit unserialisable objects.
                            json.dumps(details)
                    except Exception:
                        details = {"observation": "unknown"}
                    with self._status_lock:
                        self._status.update(details)
                        self._status["state"] = "loaded"
                    self._value = value
        return self._value

    @property
    def loaded(self) -> bool:
        return self._value is not None

    def runtime_status(self) -> dict:
        """Read observed state only; never initialise a model or import its backend."""
        with self._status_lock:
            return dict(self._status)


def slot_statuses() -> dict[str, dict]:
    with _SLOTS_LOCK:
        slots = sorted(_SLOTS.items())
    return {name: slot.runtime_status() for name, slot in slots}
