"""Audio decoding through ffmpeg so every container/codec (mp3, m4a, wav, flac, mp4 video) works the same."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np

from teb_tools.core.errors import ToolError, require

MAX_DURATION_S = 3 * 3600


def probe_duration(path: Path) -> float | None:
    if shutil.which("ffprobe") is None:
        return None
    proc = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
                          capture_output=True, timeout=30, check=False)
    try:
        return float(json.loads(proc.stdout)["format"]["duration"])
    except (KeyError, ValueError, json.JSONDecodeError):
        return None


def load_audio(path: Path, sample_rate: int, start_s: float = 0.0, end_s: float | None = None) -> tuple[np.ndarray, float]:
    """Decode to mono float32 at sample_rate. Returns (signal, total_duration_s)."""
    require(start_s >= 0, "start_s must be >= 0")
    require(end_s is None or end_s > start_s, "end_s must be greater than start_s")
    duration = probe_duration(path)
    if duration is None:
        raise ToolError("UNSUPPORTED_FORMAT", "ffprobe cannot read an audio stream from this file")
    require(duration <= MAX_DURATION_S, f"media longer than {MAX_DURATION_S}s")
    require(start_s < duration, f"start_s {start_s} beyond media duration {duration:.2f}s")
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{start_s}"]
    if end_s is not None:
        cmd += ["-t", f"{end_s - start_s}"]
    cmd += ["-i", str(path), "-vn", "-ac", "1", "-ar", str(sample_rate), "-f", "f32le", "-"]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=600, check=False)
    except subprocess.TimeoutExpired as exc:
        raise ToolError("TOOL_FAILED", "ffmpeg decoding exceeded 600s") from exc
    if proc.returncode != 0 or not proc.stdout:
        raise ToolError("UNSUPPORTED_FORMAT", f"ffmpeg could not decode audio: {proc.stderr[-300:].decode(errors='replace')}")
    return np.frombuffer(proc.stdout, dtype=np.float32).copy(), duration
