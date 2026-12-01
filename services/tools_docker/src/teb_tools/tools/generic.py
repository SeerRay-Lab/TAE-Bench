"""General-purpose tools replacing the harness's built-ins: shell, python, read, write, edit, glob, grep, submit_answer.

Behaviour follows opencode 1.18.31 (packages/opencode/src/tool/*.ts). read/write/edit/glob/grep work directly on the
run's workspace (shared with the task container); shell/python execute inside the task container.
"""

import base64
import io
import json
import shutil
import subprocess
import urllib.error
import urllib.request
from pathlib import Path
from typing import Annotated, Any

from teb_tools.core import editing, protocol, remote, workspace
from teb_tools.core.errors import ToolError
from teb_tools.core.registry import Field, tool
from teb_tools.core.result import ReturnedImage, ToolResult

DEFAULT_READ_LIMIT = 2000
MAX_LINE_LENGTH = 2000
MAX_READ_BYTES = 50 * 1024
RESULT_LIMIT = 100
DEFAULT_TIMEOUT_MS = 120_000
MAX_TIMEOUT_MS = 600_000
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"}
REDIRECTS = {  # file types read cannot show, and the tool that handles them
    **dict.fromkeys([".pdf", ".doc", ".docx", ".ppt", ".pptx", ".xls", ".xlsx", ".odt", ".ods", ".odp"], "document"),
    **dict.fromkeys([".mp3", ".wav", ".m4a", ".flac", ".ogg", ".aac", ".mp4", ".mov", ".mkv", ".webm"], "asr/exif"),
    **dict.fromkeys([".zip", ".tar", ".gz", ".7z"], "shell (unzip/tar)"),
}
BINARY_EXTENSIONS = {".exe", ".dll", ".so", ".class", ".jar", ".war", ".bin", ".dat", ".obj", ".o", ".a", ".lib",
                     ".wasm", ".pyc", ".pyo", ".sqlite", ".db"}


def _shown(path: Path) -> str:
    """Path as the model should see it: /workspace/... inside a run (absolute elsewhere on the machine)."""
    rel = workspace.relative(path)
    run = protocol.current_run.get()
    if rel.startswith("/"):
        return rel
    if run and run.root:
        return workspace.VIRTUAL_ROOT if rel == "." else f"{workspace.VIRTUAL_ROOT}/{rel}"
    return rel


def _remote_run():
    return workspace.remote_var.get()


def _is_binary(path: Path, sample: bytes) -> bool:
    if path.suffix.lower() in BINARY_EXTENSIONS:
        return True
    if not sample:
        return False
    if b"\x00" in sample:
        return True
    odd = sum(1 for b in sample if b < 9 or 13 < b < 32)
    return odd / len(sample) > 0.3


def _decode(raw: bytes) -> str:
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1")


# ----------------------------------------------------------------------------------------------------------- read
@tool("read", """
Read a text file or list a directory in the workspace.

- By default returns up to 2000 lines from the start of the file; `offset` is the 1-indexed line to start from,
  `limit` the number of lines. To read later sections, call again with a larger offset. Avoid tiny repeated slices.
- Each line is prefixed with its number as `<line>: <content>`. Lines longer than 2000 characters are truncated.
  Output is capped at 50 KB; the footer says how to continue.
- For a directory, entries are listed one per line with a trailing `/` for subdirectories.
- Image files (png, jpg, gif, webp, bmp) are returned as images you can look at.
- PDF/Office documents, audio/video and archives are not readable here: use `document`, `asr`/`exif` or `shell`.
- Use `grep` to find content in large files, `glob` to find files by name.
""")
def read(
    path: Annotated[str, Field(description="File or directory path, e.g. /workspace/data/notes.txt")],
    offset: Annotated[int, Field(ge=1, description="1-indexed line (or entry) to start from")] = 1,
    limit: Annotated[int, Field(ge=1, description="Maximum number of lines (or entries) to return")] = DEFAULT_READ_LIMIT,
) -> ToolResult:
    target = workspace.resolve_path(path, allow_dir=True, materialize=False)
    if target.is_dir():
        if _remote_run() is not None:
            entries = remote.fs(_remote_run(), "list", path=workspace.to_remote(path))["entries"]
            items = sorted(e["name"] + "/" if e["type"] == "dir" else e["name"] for e in entries)
        else:
            items = sorted((p.name + "/" if p.is_dir() else p.name) for p in target.iterdir())
        sliced = items[offset - 1:offset - 1 + limit]
        more = offset - 1 + len(sliced) < len(items)
        footer = (f"(Showing {len(sliced)} of {len(items)} entries. Use offset={offset + len(sliced)} to continue.)"
                  if more else f"({len(items)} entries)")
        return ToolResult(text="\n".join([f"<path>{_shown(target)}</path>", "<type>directory</type>", "<entries>",
                                          *sliced, "", footer, "</entries>"]), self_limited=True)
    suffix = target.suffix.lower()
    if suffix in IMAGE_EXTENSIONS:
        from PIL import Image

        with Image.open(target) as im:
            size = im.size
        return ToolResult(text=f"Image read successfully: {_shown(target)} ({size[0]}x{size[1]} px)",
                          images=[ReturnedImage(path=target, label="read")])
    if suffix in REDIRECTS:
        raise ToolError("UNSUPPORTED_FORMAT", f"read cannot open {suffix} files; use {REDIRECTS[suffix]} instead")
    with target.open("rb") as fh:
        sample = fh.read(4096)
    if _is_binary(target, sample):
        raise ToolError("UNSUPPORTED_FORMAT", f"Cannot read binary file: {_shown(target)}")

    lines = _decode(target.read_bytes()).replace("\r\n", "\n").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    total = len(lines)
    if offset > total and not (total == 0 and offset == 1):
        raise ToolError("INVALID_ARGS", f"Offset {offset} is out of range for this file ({total} lines)")
    out, size, cut = [], 0, False
    for number in range(offset, min(total, offset - 1 + limit) + 1):
        text = lines[number - 1]
        if len(text) > MAX_LINE_LENGTH:
            text = text[:MAX_LINE_LENGTH] + f"... (line truncated to {MAX_LINE_LENGTH} chars)"
        entry = f"{number}: {text}"
        cost = len(entry.encode("utf-8")) + 1
        if size + cost > MAX_READ_BYTES:
            cut = True
            break
        out.append(entry)
        size += cost
    last = offset + len(out) - 1
    if cut:
        footer = f"(Output capped at 50 KB. Showing lines {offset}-{last}. Use offset={last + 1} to continue.)"
    elif last < total:
        footer = f"(Showing lines {offset}-{last} of {total}. Use offset={last + 1} to continue.)"
    else:
        footer = f"(End of file - total {total} lines)"
    return ToolResult(text="\n".join([f"<path>{_shown(target)}</path>", "<type>file</type>", "<content>", *out, "",
                                      footer, "</content>"]), self_limited=True)


# ---------------------------------------------------------------------------------------------------------- write
@tool("write", """
Write a file in the workspace. Creates missing parent directories and overwrites an existing file.
Prefer `edit` for changing part of an existing file.
""")
def write(
    path: Annotated[str, Field(description="File path, e.g. /workspace/out/report.csv")],
    content: Annotated[str, Field(description="Full content to write")],
) -> ToolResult:
    size = len(content.encode("utf-8"))
    if _remote_run() is not None:  # write straight into the task container, as the task user
        remote_path = workspace.to_remote(path)
        target = workspace.local_of(remote_path)
        data = content.encode("utf-8")
        reply = remote.write_bytes(_remote_run(), remote_path, data)
        workspace.note_remote_write(target, data, reply)
        return ToolResult(text=f"Wrote file successfully: {_shown(target)} "
                               f"({'created' if reply['created'] else 'overwritten'}, {size} bytes)")
    target = workspace.resolve_path(path, must_exist=False)
    if target.is_dir():
        raise ToolError("INVALID_ARGS", f"path is a directory: {_shown(target)}")
    existed = target.exists()
    workspace.make_parents(target)
    target.write_text(content, encoding="utf-8")
    workspace.give_to_task_user(target)
    return ToolResult(text=f"Wrote file successfully: {_shown(target)} ({'overwritten' if existed else 'created'}, "
                           f"{size} bytes)")


# ----------------------------------------------------------------------------------------------------------- edit
@tool("edit", """
Replace text in a file.

- Fails if `old_string` is not found ("Could not find old_string") or is found more than once ("Found multiple
  matches"): add surrounding lines to make it unique, or set `replace_all` to change every occurrence.
- Copy text exactly as it appears in the file, without the `<line>: ` prefix shown by `read`; small differences in
  indentation or whitespace are tolerated.
- With an empty `old_string` on a path that does not exist yet, creates the file with `new_string`.
""")
def edit(
    path: Annotated[str, Field(description="File to modify")],
    old_string: Annotated[str, Field(description="The text to replace")],
    new_string: Annotated[str, Field(description="The replacement (must differ from old_string)")],
    replace_all: Annotated[bool, Field(description="Replace every occurrence of old_string")] = False,
) -> ToolResult:
    target = workspace.resolve_path(path, must_exist=False)
    run = _remote_run()

    def store(data: bytes) -> None:
        if run is not None:  # straight into the task container, as the task user
            workspace.note_remote_write(target, data, remote.write_bytes(run, workspace.to_remote(path), data))
        else:
            workspace.make_parents(target)
            target.write_bytes(data)
            workspace.give_to_task_user(target)

    if old_string == "" and not target.exists():
        store(new_string.encode("utf-8"))
        return ToolResult(text=f"Created {_shown(target)}.")
    if not target.exists():
        raise ToolError("FILE_NOT_FOUND", f"not found: {path}")
    if target.is_dir():
        raise ToolError("INVALID_ARGS", f"path is a directory, not a file: {_shown(target)}")
    raw = target.read_bytes()
    bom = raw.startswith(b"\xef\xbb\xbf")
    content = _decode(raw)
    ending = "\r\n" if "\r\n" in content else "\n"

    def to_ending(text: str) -> str:
        text = text.replace("\r\n", "\n")
        return text.replace("\n", "\r\n") if ending == "\r\n" else text

    updated, count = editing.replace(content, to_ending(old_string), to_ending(new_string), replace_all)
    store((b"\xef\xbb\xbf" if bom else b"") + updated.encode("utf-8"))
    return ToolResult(text=f"Edit applied successfully ({count} replacement{'s' if count != 1 else ''}).")


# ------------------------------------------------------------------------------------------------------ glob/grep
def _search_dir(path: str | None) -> Path:
    target = workspace.resolve_path(path or ".", allow_dir=True, materialize=False)
    if not target.is_dir():
        raise ToolError("INVALID_ARGS", f"path must be a directory: {_shown(target)}")
    return target


class _RemoteRg:
    """ripgrep run inside the task container (as the task user); mimics the Popen interface used below."""

    def __init__(self, args: list[str], cwd: Path):
        reply = remote.fs(_remote_run(), "rg", args=args, cwd=workspace.remote_of(cwd))
        self.stdout = io.BytesIO(base64.b64decode(reply["stdout_b64"]))
        self.returncode = reply["returncode"]

    def kill(self) -> None:
        pass

    def wait(self) -> int:
        return self.returncode


def _rg(args: list[str], cwd: Path):
    if _remote_run() is not None:
        return _RemoteRg(args, cwd)
    binary = shutil.which("rg")
    if not binary:
        raise ToolError("TOOL_FAILED", "ripgrep is not installed")
    return subprocess.Popen([binary, *args], cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)


def _glob_pattern(pattern: str, base: Path) -> str:
    """ripgrep matches --glob patterns against paths relative to the search directory, so an absolute pattern
    ('/workspace/data/*.csv') never matched and the model was told (ok) that existing files do not exist
    An absolute pattern inside the search directory is made relative to it; any other
    absolute pattern is an error the model can act on."""
    if not pattern.startswith("/"):
        return pattern
    shown = _shown(base).rstrip("/")
    if pattern.startswith(shown + "/") and pattern[len(shown) + 1:].strip("/"):
        return pattern[len(shown) + 1:]
    raise ToolError("INVALID_ARGS", f"glob patterns are matched relative to the search directory {shown or '/'}: "
                                    "use a relative pattern such as 'data/*.csv' (and path= for another directory)")


@tool("glob", """
Find files by name pattern, e.g. "**/*.csv" or "reports/*.pdf". Returns matching file paths (at most 100).
""")
def glob(
    pattern: Annotated[str, Field(description="Glob pattern to match file paths against")],
    path: Annotated[str | None, Field(description="Directory to search in; omit for the workspace root")] = None,
) -> ToolResult:
    base = _search_dir(path)
    proc = _rg(["--files", "--hidden", "--no-messages", "--sort", "path", "--glob", _glob_pattern(pattern, base), "--glob", "!.git"], base)
    files = []
    for raw in proc.stdout:
        files.append(_shown(base / raw.decode("utf-8", "replace").rstrip("\n")))
        if len(files) >= RESULT_LIMIT:
            break
    proc.kill()
    proc.wait()
    if not files:
        return ToolResult(text="No files found")
    lines = list(files)
    if len(files) == RESULT_LIMIT:
        lines += ["", f"(Results are truncated: showing first {RESULT_LIMIT} results. Use a more specific path or "
                      "pattern.)"]
    return ToolResult(text="\n".join(lines))


@tool("grep", """
Search file contents with a regular expression (ripgrep syntax, e.g. "log.*Error", "total\\s+\\d+").
Returns matching lines grouped by file with line numbers (at most 100 matches). Filter files with `include`
(e.g. "*.csv", "*.{md,txt}"). Searches plain-text files only: use `document` to search inside PDF/Office files.
""")
def grep(
    pattern: Annotated[str, Field(description="Regular expression to search for")],
    path: Annotated[str | None, Field(description="Directory or file to search; omit for the workspace root")] = None,
    include: Annotated[str | None, Field(description='File name pattern to include, e.g. "*.csv"')] = None,
) -> ToolResult:
    target = workspace.resolve_path(path or ".", allow_dir=True, materialize=False)
    base = target if target.is_dir() else target.parent
    args = ["--json", "--hidden", "--no-messages", "--sort", "path", "--glob", "!.git"]
    if include:
        args += ["--glob", include]
    args += ["--regexp", pattern, workspace.remote_of(target) if _remote_run() is not None else str(target)]
    proc = _rg(args, base)
    rows = []
    for raw in proc.stdout:
        event = json.loads(raw)
        if event.get("type") != "match":
            continue
        data = event["data"]
        text = (data.get("lines", {}).get("text") or "").rstrip("\n")
        if len(text) > MAX_LINE_LENGTH:
            text = text[:MAX_LINE_LENGTH] + "..."
        rows.append((data["path"]["text"], data["line_number"], text))
        if len(rows) >= RESULT_LIMIT:
            break
    proc.kill()
    proc.wait()
    if proc.returncode == 2 and not rows:
        raise ToolError("INVALID_ARGS", f"invalid regular expression: {pattern}")
    if not rows:
        return ToolResult(text="No files found")
    truncated = len(rows) == RESULT_LIMIT
    out = [f"Found {len(rows)} matches{' (more matches available)' if truncated else ''}"]
    current = None
    for file, line, text in rows:
        if file != current:
            if current is not None:
                out.append("")
            current = file
            out.append(f"{_shown(workspace.local_of(file) if _remote_run() is not None else Path(file))}:")
        out.append(f"  Line {line}: {text}")
    if truncated:
        out += ["", "(Results truncated. Consider using a more specific path or pattern.)"]
    return ToolResult(text="\n".join(out))


# --------------------------------------------------------------------------------------------------- shell/python
def _exec(payload: dict, timeout_ms: int) -> ToolResult:
    if not 0 < timeout_ms <= MAX_TIMEOUT_MS:
        raise ToolError("INVALID_ARGS", f"timeout_ms must be between 1 and {MAX_TIMEOUT_MS}")
    run = protocol.current_run.get()
    if run is None or not run.exec_url:
        raise ToolError("TOOL_FAILED", "no task container is attached to this run")
    request = urllib.request.Request(
        run.exec_url.rstrip("/") + "/exec", data=json.dumps({**payload, "timeout_ms": timeout_ms}).encode(),
        headers={"Content-Type": "application/json", "X-TEB-Exec-Token": run.exec_token or ""})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        reply = json.loads(opener.open(request, timeout=timeout_ms / 1000 + 30).read())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:500]
        if exc.code == 400:
            raise ToolError("INVALID_ARGS", detail) from exc
        raise ToolError("TOOL_FAILED", f"task container error {exc.code}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        if run.closing or run.finished:   # the run ended while the call was in flight: its container is being removed
            raise ToolError("RUN_FINISHED", "the run is over; the task container has been removed") from exc
        raise ToolError("TOOL_FAILED", f"task container unreachable: {exc}") from exc
    output = reply.get("output") or ""
    if reply.get("timed_out"):
        tail = output[-4000:]
        raise ToolError("EXEC_TIMEOUT", f"command exceeded timeout_ms={timeout_ms} and was killed. "
                                        f"Last output:\n{tail or '(no output)'}")
    text = output.rstrip("\n") or "(no output)"
    return ToolResult(text=f"{text}\n\n(exit code {reply.get('exit_code')})", keep_tail=True)


@tool("shell", """
Run a bash command in the task container (Linux, no direct internet access, passwordless sudo) with /workspace as the working directory.

- Each call starts a fresh shell: `cd` and shell variables do not carry over; use `workdir` instead of `cd`, and
  chain dependent commands with `&&`.
- stdout and stderr are returned together, followed by the exit code. A non-zero exit code is reported, not raised.
- Default timeout 120000 ms, maximum 600000 ms.
- Long output is truncated (last 2000 lines / 50 KB kept); the full output is saved to a file you can grep or read.
- Preinstalled: coreutils, jq, ripgrep, sqlite3, unzip, python3 with numpy, pandas, scipy, openpyxl, matplotlib,
  sympy. Prefer the dedicated tools for reading, writing, editing and searching files.
""", kind="exec")
def shell(
    command: Annotated[str, Field(description="The bash command to run")],
    timeout_ms: Annotated[int, Field(description="Timeout in milliseconds (default 120000, max 600000)")] = DEFAULT_TIMEOUT_MS,
    workdir: Annotated[str | None, Field(description="Working directory inside /workspace (default /workspace)")] = None,
) -> ToolResult:
    if not command.strip():
        raise ToolError("INVALID_ARGS", "command is empty")
    return _exec({"mode": "shell", "command": command, "workdir": workdir}, timeout_ms)


@tool("python", """
Run a Python 3.12 program in the task container (no direct internet access) with /workspace as the working directory.
Each call is a fresh interpreter: variables do not carry over, pass data through files. print() what you need.
Available: standard library, numpy, pandas, scipy, openpyxl, matplotlib (Agg backend), sympy.
Output handling and timeouts are the same as `shell`.
""", kind="exec")
def python(
    code: Annotated[str, Field(description="Python source code to execute")],
    timeout_ms: Annotated[int, Field(description="Timeout in milliseconds (default 120000, max 600000)")] = DEFAULT_TIMEOUT_MS,
) -> ToolResult:
    if not code.strip():
        raise ToolError("INVALID_ARGS", "code is empty")
    return _exec({"mode": "python", "code": code}, timeout_ms)


# ------------------------------------------------------------------------------------------------- submit_answer
_TYPES = {"number": (int, float), "integer": (int,), "string": (str,), "boolean": (bool,), "array": (list,),
          "object": (dict,)}


def _type_ok(value: Any, expected: str) -> bool:
    if expected in ("any", "", None):
        return True
    if expected in ("number", "integer") and isinstance(value, bool):
        return False
    return isinstance(value, _TYPES.get(expected, (object,)))


@tool("submit_answer", """
Submit the final answer and end the task. Call it exactly once, after all required files are written.
`answer` maps every answer field named in the task to its value. The format is checked (all fields present, value
types); if it is invalid you get the problems back and can submit again.
""", kind="control")
def submit_answer(
    answer: Annotated[dict[str, Any], Field(description='e.g. {"total": 12.5}')],
) -> ToolResult:
    run = protocol.current_run.get()
    step = run.step if run else 1
    schema = (run.answer_schema if run else None) or {}
    problems = []
    for name, spec in schema.items():
        if name not in answer:
            problems.append(f"missing field {name!r}")
    if schema:
        extra = sorted(set(answer) - set(schema))
        if extra:
            problems.append(f"unknown fields {extra}; expected exactly {sorted(schema)}")
    for name, value in answer.items():
        expected = (schema.get(name) or {}).get("type")
        if name in schema and not _type_ok(value, expected):
            problems.append(f"field {name!r}: value must be of type {expected}")
    if problems:
        shape = ", ".join(f'"{n}": <{(spec or {}).get("type") or "value"}>' for n, spec in schema.items())
        hint = f" - expected answer={{{shape}}}" if schema else ""
        raise ToolError("PROTOCOL_ERROR", "answer not accepted: " + "; ".join(problems) + hint)
    record = {"answer": dict(answer), "submitted_at_step": step}
    target = workspace.current_root() / "_teb" / "answer.json"
    workspace.make_parents(target)
    target.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    workspace.give_to_task_user(target)
    if run and run.registered:
        protocol.finish_run(run, "submitted")
    return ToolResult(text="Answer submitted. The task is complete: do not call any more tools.")

