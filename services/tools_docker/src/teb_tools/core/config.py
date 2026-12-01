"""Runtime configuration, read from the environment once at import time."""

import os
from pathlib import Path

VERSION = "teb-tools/0.2.0"

WORKSPACE = Path(os.environ.get("TEB_WORKSPACE", "/workspace")).resolve()
CACHE_DIR = Path(os.environ.get("TEB_CACHE", "/cache"))
LOG_DIR = Path(os.environ.get("TEB_LOGS", "/logs"))
DATA_DIR = Path(os.environ.get("TEB_DATA", "/app/data"))
MODEL_DIR = Path(os.environ.get("TEB_MODELS", "/models"))

# Where tools write derived artifacts (crops, annotated images, rendered pages).
OUTPUT_SUBDIR = "_teb"

# live: always hit the network; record: replay if cached, otherwise call and store; replay: cache only.
NET_MODE = os.environ.get("TEB_NET_MODE", "record")
PROXY = os.environ.get("TEB_PROXY") or None
SEARXNG_URL = os.environ.get("TEB_SEARXNG_URL", "http://searxng:8080")
AMAP_KEY = os.environ.get("AMAP_KEY") or None
# Wikimedia/Nominatim policies ask bots for a contact URL or email; set TEB_USER_AGENT to one you own.
HTTP_USER_AGENT = (os.environ.get("TEB_USER_AGENT")
                   or "TAE-Bench (LLM tool-use benchmark runtime)")

DEVICE = os.environ.get("TEB_DEVICE", "auto")  # auto | cpu | cuda | cuda:N
MIN_FREE_GPU_MB = int(os.environ.get("TEB_MIN_FREE_GPU_MB", "3000"))

# Tool calls must belong to a registered run. TEB_ALLOW_LOCAL=1 (dev only, e.g. utils/smoke_tools.py) lets calls
# without one run against the server workspace itself.
ALLOW_LOCAL = os.environ.get("TEB_ALLOW_LOCAL", "0") == "1"

HOST = os.environ.get("TEB_HOST", "0.0.0.0")
PORT = int(os.environ.get("TEB_PORT", "8080"))
