"""teb-tools server: every registered tool over MCP (streamable HTTP, /mcp) and REST (/v1/tools/{name})."""

import base64
import importlib
import importlib.metadata
import inspect
import ipaddress
import os
import typing
from typing import Any

import anyio
import uvicorn
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import CallToolResult, ImageContent, TextContent
from starlette.requests import Request
from starlette.responses import JSONResponse

from teb_tools.core import config, models, protocol, runtime_info
from teb_tools.core.errors import ToolError
from teb_tools.core.registry import TOOLS, ToolSpec
from teb_tools.core.trajectory import channel_var, run_id_var

TOOL_MODULES = [
    "calculator", "datetime_calc", "units", "text_stats", "hash_codec", "barcode_exif",
    "vision_measure", "document", "ocr", "vision_models", "audio_models", "rag_search", "web", "poi", "generic",
]
for module in TOOL_MODULES:
    importlib.import_module(f"teb_tools.tools.{module}")
SERVICE_IDENTITY = runtime_info.service_identity()


def _source_sha256() -> str:
    """Fingerprint of the tool source this server runs (bind-mounted from the checkout): runs record it so every
    machine of a multi-machine evaluation can be checked to run the same tool code."""
    import hashlib
    from pathlib import Path
    root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        if "__pycache__" not in path.parts:
            digest.update(path.relative_to(root).as_posix().encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


SOURCE_SHA256 = _source_sha256()
# opencode (Bun fetch) drops an MCP request that has been silent for ~4-5 minutes. Long calls (shell/python up to
# 600 s, asr, index builds) therefore send a progress notification every KEEPALIVE_S on the SSE response, which also
# resets the MCP request timeout on the client (callTool uses resetTimeoutOnProgress).
KEEPALIVE_S = float(os.environ.get("TEB_MCP_KEEPALIVE_S", "20"))

INSTRUCTIONS = """TEB tool runtime. Your files live under /workspace; pass paths relative to it or absolute (/workspace/...).
Every result starts with [step N]. Image coordinates are pixels of the original image with EXIF orientation
applied: origin top-left, x to the right, y downward. Derived artifacts (crops, renders, downloads) are written
under _teb/. Errors are reported as [CODE] message. Finish with submit_answer."""


def _published(annotation, default):
    """Optional parameters are published as their plain type (not anyOf[type, null]): with the null branch some
    providers send arrays as JSON strings. Only the published schema changes; calls are still validated against the
    real signature, where None stays allowed."""
    if default is not None:
        return annotation
    meta = ()
    base = annotation
    if typing.get_origin(base) is typing.Annotated:
        base, *meta = typing.get_args(base)
    if typing.get_origin(base) in (typing.Union, getattr(__import__("types"), "UnionType", typing.Union)):
        rest = [a for a in typing.get_args(base) if a is not type(None)]
        if len(rest) == 1 and len(rest) < len(typing.get_args(base)):
            base = rest[0]
            return typing.Annotated[(base, *meta)] if meta else base
    return annotation


def _schema_stub(spec: ToolSpec):
    """A signature-only stand-in so FastMCP derives the tool's JSON schema from its handler."""
    hints = typing.get_type_hints(spec.fn, include_extras=True)
    params = [p.replace(annotation=_published(hints.get(p.name, p.annotation), p.default),
                        kind=inspect.Parameter.KEYWORD_ONLY)
              for p in inspect.signature(spec.fn).parameters.values()]

    async def stub(**kwargs):  # never called: TebMCP.call_tool dispatches through the protocol layer
        raise RuntimeError("dispatched by TebMCP.call_tool")

    stub.__signature__ = inspect.Signature(params)
    stub.__annotations__ = {p.name: p.annotation for p in params}
    stub.__name__ = spec.name
    stub.__doc__ = spec.description
    return stub


class TebMCP(FastMCP):
    async def list_tools(self):
        listed = await super().list_tools()
        run = protocol.RUNS.get(run_id_var.get())
        if run is not None and run.allowed_tools is not None:
            listed = [tool for tool in listed if tool.name in run.allowed_tools]
        return listed

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> CallToolResult:
        channel_var.set("mcp")
        try:
            ctx = self.get_context()
        except Exception:  # noqa: BLE001 - no request context (direct call): no keep-alive
            ctx = None
        done = anyio.Event()

        async def keepalive():
            beats = 0
            while not done.is_set():
                with anyio.move_on_after(KEEPALIVE_S):
                    await done.wait()
                if done.is_set():
                    return
                beats += 1
                try:
                    if ctx is not None:
                        await ctx.report_progress(progress=beats * KEEPALIVE_S, message=f"{name} running")
                except Exception:  # noqa: BLE001 - a lost notification must never fail the call
                    pass

        async with anyio.create_task_group() as tg:
            tg.start_soon(keepalive)
            try:
                outcome = await anyio.to_thread.run_sync(lambda: protocol.dispatch(name, arguments))
            finally:
                done.set()
        content: list = [TextContent(type="text", text=outcome.text)]
        content += [ImageContent(type="image", data=base64.b64encode(png).decode(), mimeType=mime)
                    for png, mime in outcome.images]
        return CallToolResult(content=content, isError=not outcome.ok)


mcp = TebMCP(
    "teb-tools",
    instructions=INSTRUCTIONS,
    stateless_http=True,
    json_response=False,          # SSE responses: progress notifications keep long calls alive (KEEPALIVE_S)
    streamable_http_path="/mcp",
    transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
)
for tool_spec in TOOLS.values():
    mcp.add_tool(_schema_stub(tool_spec), name=tool_spec.name, description=tool_spec.description,
                 structured_output=False)


def _versions() -> dict:
    names = ["mcp", "torch", "transformers", "rapidocr", "onnxruntime", "zxing-cpp", "pypdfium2", "pdfplumber",
             "librosa", "beat_this", "sentence-transformers", "pint", "holidays", "tzdata", "trafilatura", "sympy"]
    out = {}
    for name in names:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


@mcp.custom_route("/health", methods=["GET"])
async def health(_: Request) -> JSONResponse:
    snapshot = config.DATA_DIR / "eurofxref-hist.snapshot_date"
    device = await anyio.to_thread.run_sync(lambda: runtime_info.device_snapshot(
        config.DEVICE, models.slot_statuses(), min_free_gpu_mb=config.MIN_FREE_GPU_MB))
    return JSONResponse({
        "status": "ok", "version": config.VERSION, "tool_count": len(TOOLS),
        "protocol_features": ["allowed_tools_v1", "run_close_settled_v1", "snapshot_pull_v1"],
        "tools": {name: spec.kind for name, spec in sorted(TOOLS.items())},
        "net_mode": config.NET_MODE, "amap_configured": config.AMAP_KEY is not None,
        "workspace": str(config.WORKSPACE), "ecb_snapshot_date": snapshot.read_text().strip() if snapshot.exists() else None,
        "models": models.manifest(), "packages": _versions(),
        "service_identity": SERVICE_IDENTITY, "device": device, "source_sha256": SOURCE_SHA256,
        "mcp_keepalive_s": KEEPALIVE_S,
    })


@mcp.custom_route("/v1/tools", methods=["GET"])
async def list_tools(_: Request) -> JSONResponse:
    listed = await mcp.list_tools()
    return JSONResponse([{"name": t.name, "description": t.description, "input_schema": t.inputSchema} for t in listed])


@mcp.custom_route("/v1/tools/{name}", methods=["POST"])
async def call_tool_rest(request: Request) -> JSONResponse:
    """REST mirror of the MCP tools (scripts, gold paths): same protocol, JSON envelope."""
    name = request.path_params["name"]
    run_id_var.set(request.headers.get("x-teb-run-id", "-"))
    channel_var.set("rest")
    try:
        body = await request.json()
    except (ValueError, UnicodeDecodeError):
        body = None
    args = body.get("args") if isinstance(body, dict) else None
    if not isinstance(args, dict):
        return JSONResponse({"ok": False, "tool": name, "step": None, "text": None,
                             "error": {"code": "INVALID_ARGS", "message": 'body must be JSON {"args": {...}}',
                                       "blame": "model"}}, status_code=400)
    outcome = await anyio.to_thread.run_sync(lambda: protocol.dispatch(name, args))
    error = outcome.error
    return JSONResponse({"ok": outcome.ok, "tool": name, "step": outcome.step, "text": outcome.text,
                         "images": len(outcome.images),
                         "error": {"code": error.code, "message": error.message, "blame": error.blame} if error else None})


@mcp.custom_route("/v1/runs", methods=["POST"])
async def register_run(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
        # registration pulls the initial state out of the task container: keep the event loop free meanwhile
        run = await anyio.to_thread.run_sync(lambda: protocol.register_run(payload))
    except ToolError as exc:
        return JSONResponse({"ok": False, "error": {"code": exc.code, "message": exc.message}}, status_code=400)
    return JSONResponse({"ok": True, "run": run.public()})


@mcp.custom_route("/v1/runs/{run_id}", methods=["GET"])
async def get_run(request: Request) -> JSONResponse:
    return JSONResponse(protocol.get_run(request.path_params["run_id"]).public())


@mcp.custom_route("/v1/runs/{run_id}/close", methods=["POST"])
async def close_run(request: Request) -> JSONResponse:
    return JSONResponse(await anyio.to_thread.run_sync(lambda: protocol.close_run(request.path_params["run_id"])))


# Task containers share a network with this server; code running in them must not call tools directly.
BLOCKED_NETWORKS = [ipaddress.ip_network(n) for n in os.environ.get("TEB_BLOCKED_SUBNETS", "").split(",") if n]


# Tool calls (incl. shell/python proxied to task containers for up to 600 s) run on anyio's worker threads; its default
# limit of 40 caps how many calls all concurrent runs can have in flight. TEB_TOOL_THREADS raises it (0 = default).
TOOL_THREADS = int(os.environ.get("TEB_TOOL_THREADS", "0") or 0)


class RunIdMiddleware:
    """Copies X-TEB-Run-Id into a contextvar and refuses requests coming from task-container networks."""

    def __init__(self, app):
        self.app = app
        self._threads_set = False

    async def __call__(self, scope, receive, send):
        if TOOL_THREADS > 0 and not self._threads_set:  # the limiter belongs to the running event loop
            anyio.to_thread.current_default_thread_limiter().total_tokens = TOOL_THREADS
            self._threads_set = True
        if scope["type"] == "http":
            client = (scope.get("client") or ("0.0.0.0", 0))[0]
            try:
                blocked = any(ipaddress.ip_address(client) in net for net in BLOCKED_NETWORKS)
            except ValueError:
                blocked = False
            if blocked:
                await JSONResponse({"error": "forbidden"}, status_code=403)(scope, receive, send)
                return
            headers = dict(scope.get("headers") or [])
            run_id_var.set(headers.get(b"x-teb-run-id", b"-").decode("latin-1"))
        await self.app(scope, receive, send)


def create_app():
    return RunIdMiddleware(mcp.streamable_http_app())


def main() -> None:
    config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    uvicorn.run(create_app(), host=config.HOST, port=config.PORT, log_level="info", lifespan="on")


if __name__ == "__main__":
    main()
