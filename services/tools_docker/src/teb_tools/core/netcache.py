"""Record/replay layer for every networked tool.

Real upstream responses are stored once and replayed afterwards, so all models evaluated later see
byte-identical search results, pages and POI records. Keys hash the tool, provider and request.
"""

import base64
import hashlib
import json
import os
import re
import threading
import time
from dataclasses import dataclass

import httpx

from teb_tools.core import config
from teb_tools.core.errors import ToolError

_CHALLENGE = re.compile(rb"captcha|verify (?:that )?you(?:'| a)re (?:not a robot|human)|are you a robot|"
                        rb"javascript is required|enable javascript and cookies|just a moment\.\.\.|cf_chl_opt", re.IGNORECASE)


def _challenge(body: bytes) -> bool:
    """A bot wall (captcha, JavaScript wall, Cloudflare challenge) instead of the page: such walls are short pages;
    real pages that merely mention JavaScript in a <noscript> note are long and are still recorded."""
    return len(body) < 40000 and bool(_CHALLENGE.search(body))

_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


@dataclass
class HttpReply:
    status: int
    url: str
    headers: dict
    body: bytes
    cache: str  # "hit" | "recorded" | "live"
    recorded_at: str

    def json(self):
        return json.loads(self.body.decode("utf-8"))

    def text(self) -> str:
        charset = "utf-8"
        ctype = self.headers.get("content-type", "")
        if "charset=" in ctype:
            charset = ctype.split("charset=")[-1].split(";")[0].strip() or "utf-8"
        return self.body.decode(charset, errors="replace")


def _key(namespace: str, method: str, url: str, params: dict | None) -> str:
    material = json.dumps([namespace, method.upper(), url, params or {}], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(material.encode()).hexdigest()


def _lock_for(key: str) -> threading.Lock:
    with _locks_guard:
        return _locks.setdefault(key, threading.Lock())


_KEEP_HEADERS = ("content-type", "content-length", "last-modified", "date", "content-disposition")


def http_get(namespace: str, url: str, params: dict | None = None, *, use_proxy: bool = True,
             timeout: float = 20.0, headers: dict | None = None, max_bytes: int = 30_000_000,
             redact_params: tuple[str, ...] = ()) -> HttpReply:
    """GET through the record/replay cache. `redact_params` are excluded from the key (API keys)."""
    key_params = {k: v for k, v in (params or {}).items() if k not in redact_params}
    key = _key(namespace, "GET", url, key_params)
    path = config.CACHE_DIR / "net" / namespace / key[:2] / f"{key}.json"

    with _lock_for(key):
        if config.NET_MODE in ("record", "replay") and path.exists():
            stored = json.loads(path.read_text(encoding="utf-8"))
            return HttpReply(stored["status"], stored["url"], stored["headers"],
                             base64.b64decode(stored["body_b64"]), "hit", stored["recorded_at"])
        if config.NET_MODE == "replay":
            raise ToolError("REPLAY_MISS", f"no recorded response for this {namespace} request (replay mode)")

        request_headers = {"User-Agent": config.HTTP_USER_AGENT}
        request_headers.update(headers or {})
        proxy = config.PROXY if use_proxy else None
        try:
            # trust_env=False: proxy use is decided per call, never inherited from HTTP(S)_PROXY.
            with httpx.Client(proxy=proxy, timeout=timeout, follow_redirects=True, trust_env=False) as client:
                with client.stream("GET", url, params=params, headers=request_headers) as resp:
                    chunks, size = [], 0
                    for chunk in resp.iter_bytes():
                        size += len(chunk)
                        if size > max_bytes:
                            raise ToolError("UPSTREAM_ERROR", f"response larger than {max_bytes} bytes")
                        chunks.append(chunk)
                    body = b"".join(chunks)
                    status, final_url = resp.status_code, str(resp.url)
                    kept = {h: resp.headers[h] for h in _KEEP_HEADERS if h in resp.headers}
        except httpx.TimeoutException as exc:
            raise ToolError("UPSTREAM_TIMEOUT", f"{namespace} request timed out after {timeout}s") from exc
        except httpx.HTTPError as exc:
            raise ToolError("UPSTREAM_ERROR", f"{namespace} request failed: {type(exc).__name__}") from exc

        recorded_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        # Only plain 200 responses are frozen; transient upstream errors, 202 "processing" pages and bot challenges
        # (captcha / enable-JavaScript walls) must not be replayed to every later model.
        if config.NET_MODE == "record" and status == 200 and not _challenge(body):
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")  # replicas share /cache
            tmp.write_text(json.dumps({
                "namespace": namespace, "url": final_url, "request_url": url, "params": key_params,
                "status": status, "headers": kept, "recorded_at": recorded_at,
                "body_b64": base64.b64encode(body).decode(),
            }, ensure_ascii=False), encoding="utf-8")
            tmp.replace(path)
            cache_state = "recorded"
        else:
            cache_state = "live"
        return HttpReply(status, final_url, kept, body, cache_state, recorded_at)
