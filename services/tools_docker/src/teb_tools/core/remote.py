"""Client for the execution service of a run's task container (services/exec_docker/exec_server.py).

The task container is the one machine a run works on. teb-tools reaches it over the internal teb-exec network:
/exec runs commands, /fs does file operations as the task user, /configure and /snapshot record per-step state.
"""

import base64
import json
import urllib.error
import urllib.request

from teb_tools.core.errors import ToolError

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def call(run, path: str, payload: dict, timeout: float = 200) -> dict:
    if run is None or not run.exec_url:
        raise ToolError("ENV_UNAVAILABLE", "no execution environment registered for this run")
    request = urllib.request.Request(run.exec_url.rstrip("/") + path, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json",
                                              "X-TEB-Exec-Token": run.exec_token or ""}, method="POST")
    try:
        with _OPENER.open(request, timeout=timeout) as reply:
            return json.loads(reply.read())
    except urllib.error.HTTPError as exc:
        body = exc.read()
        try:
            message = json.loads(body).get("error", body.decode("utf-8", "replace"))
        except ValueError:
            message = body.decode("utf-8", "replace")
        raise ToolError("ENV_UNAVAILABLE", f"execution environment error: {message}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise ToolError("ENV_UNAVAILABLE", f"execution environment unreachable: {exc}") from exc


def fs(run, op: str, **fields) -> dict:
    reply = call(run, "/fs", {"op": op, **fields})
    if "error" in reply:
        err = reply["error"]
        code = err.get("code", "TOOL_FAILED")
        raise ToolError(code if code in ("FILE_NOT_FOUND", "PERMISSION_DENIED", "INVALID_ARGS", "TOOL_FAILED")
                        else "INVALID_ARGS",
                        err.get("message", "file operation failed"))
    return reply


def read_bytes(run, path: str) -> tuple[bytes, int, int]:
    reply = fs(run, "read", path=path)
    return base64.b64decode(reply["data_b64"]), reply["size"], reply["mtime_ns"]


def write_bytes(run, path: str, data: bytes) -> dict:
    return fs(run, "write", path=path, data_b64=base64.b64encode(data).decode())
