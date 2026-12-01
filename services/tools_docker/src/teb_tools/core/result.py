"""What a tool function returns: JSON data plus optional images to show the model."""

import io
import os
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

# Providers downscale large images anyway; sending a bounded size keeps the reported scale truthful.
MAX_RETURN_SIDE = int(os.environ.get("TEB_MAX_RETURN_SIDE", "1568"))


@dataclass
class ReturnedImage:
    path: Path  # full-resolution artifact on disk (inside the workspace)
    label: str = ""


@dataclass
class ToolResult:
    data: dict | None = None
    images: list[ReturnedImage] = field(default_factory=list)
    text: str | None = None     # pre-formatted output shown to the model instead of the JSON of `data`
    keep_tail: bool = False     # when the output is too long, keep its end (command output) instead of its start
    self_limited: bool = False  # the tool already paginates/limits its output (read): skip the generic cap


def encode_for_model(image_path: Path) -> tuple[bytes, str, dict]:
    """Return (png_bytes, mime, info) with the image bounded to MAX_RETURN_SIDE on its long side."""
    with Image.open(image_path) as im:
        im.load()
        width, height = im.size
        scale = min(1.0, MAX_RETURN_SIDE / max(width, height))
        if scale < 1.0:
            im = im.resize((max(1, round(width * scale)), max(1, round(height * scale))), Image.LANCZOS)
        if im.mode not in ("RGB", "L"):
            im = im.convert("RGB")
        buf = io.BytesIO()
        im.save(buf, format="PNG", optimize=True)
    info = {"file_size": [width, height], "sent_size": list(im.size), "sent_scale": round(scale, 6)}
    return buf.getvalue(), "image/png", info
