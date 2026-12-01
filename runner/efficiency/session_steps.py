"""The steps of a run as the model saw them: read from the harness's own session export (opencode session.json).

Every tool call the model made is one step, in order, with the arguments it sent and the exact text that entered its
context (after the tool server's and the harness's truncation). The tool server prefixes each result with
"[step N]"; that number links a call to the per-step machine-state snapshots. Calls the server never received (no
"[step N]", e.g. rejected by the harness) are kept as failed steps without state. `images` holds the images a call
returned to the model (data: URLs from the session's attachments), so a rule can check what a view actually showed.
"""

import json
import re
from pathlib import Path

_PREFIX = re.compile(r"\[step (\d+)\]\n?")


def _tool_parts(obj, out):
    if isinstance(obj, dict):
        if obj.get("type") == "tool" and isinstance(obj.get("state"), dict):
            out.append(obj)
        for v in obj.values():
            _tool_parts(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _tool_parts(v, out)
    return out


# Array/object parameters of the TAE-Bench tools (published schema, protocol v4). Some providers send them as JSON strings;
# the tool server decodes those before running the call (coerced_args in steps.jsonl), so the rules must see the
# decoded value too - otherwise an executed call would be judged on a string.
JSON_PARAMS = {"text_stats": {"flags"}, "barcode_decode": {"bbox"}, "exif": {"tags"}, "zoom": {"bbox"},
               "ruler": {"points", "reference_points"}, "color_picker": {"points"}, "pixel_stats": {"bbox", "target_colors"},
               "document": {"bbox"}, "ocr": {"bbox"}, "object_detect": {"bbox", "labels"}, "chart_extract": {"bbox"},
               "submit_answer": {"answer"}}


def _decode_json_args(tool: str, args: dict) -> dict:
    name = tool[4:] if tool.startswith("teb_") else tool
    for key in JSON_PARAMS.get(name, ()):
        value = args.get(key)
        if isinstance(value, str):
            try:
                decoded = json.loads(value)
            except ValueError:
                continue
            if isinstance(decoded, (list, dict)):
                args[key] = decoded
    return args


def load_session_steps(run_dir: Path) -> list[dict] | None:
    """Steps from session.json, or None when the run has no session export."""
    path = run_dir / "session.json"
    if not path.exists():
        return None
    parts = _tool_parts(json.loads(path.read_text(encoding="utf-8")), [])
    steps = []
    for part in parts:
        state = part["state"]
        text = state.get("output") if isinstance(state.get("output"), str) else (state.get("error") or "")
        m = _PREFIX.match(text or "")
        args = _decode_json_args(part.get("tool") or "", dict(state.get("input") or {}))
        args.pop("refs", None)  # legacy: sessions recorded before the refs parameter was retired carried it in args
        steps.append({"step": int(m.group(1)) if m else None,
                      "tool": re.sub(r"^teb_", "", part.get("tool") or ""),
                      "args": args,
                      "ok": state.get("status") == "completed",
                      "output": text[m.end():] if m else text,
                      "harness_truncated": bool((state.get("metadata") or {}).get("truncated")),
                      # images the tool returned into the model's context (data: URLs), e.g. what a read / zoom showed
                      "images": [a["url"] for a in state.get("attachments") or []
                                 if isinstance(a, dict) and str(a.get("url", "")).startswith("data:image")]})
    return steps
