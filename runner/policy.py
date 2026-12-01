"""Versioned run policy. Historical relay-based local-only runs remain protocol v1."""

LOCAL_TOOLS = frozenset(
    "asr audio_beat barcode_decode calculator chart_extract color_picker currency_convert "
    "datetime_calc document edit exif glob grep hash_codec object_detect ocr pixel_stats "
    "python rag_search read ruler shell submit_answer text_stats unit_convert write zoom".split()
)
NETWORK_TOOLS = frozenset({"web_fetch", "poi_search"})
# Removed in protocol v3: no reference solution needs them, about half of all searches quoted the task
# text to look for the original problem (and found published answers), and search results cannot be reproduced.
# The tool server still registers them; allowed_tools keeps them out of tools/list and out of the opencode overlay.
REMOVED_TOOLS = frozenset({"web_search", "image_search"})
# Protocol v4: same tools as v3; the system prompt names the tools as the harness exposes them
# (teb_ prefix) - with bare names some models called `submit_answer` and were refused.


def run_policy(task, requested: str = "task") -> dict:
    declaration = str(task.meta.get("network") or "").strip().lower()
    selected = requested
    if requested == "task":
        if not declaration or declaration == "none" or declaration.startswith("local-only"):
            selected = "local-only"
        elif declaration in {"online", "internet", "egress", "web"} or declaration.startswith("egress "):
            selected = "online"
        else:
            raise ValueError(f"Unrecognised task network declaration {declaration!r}; choose --protocol explicitly")
    if selected not in {"local-only", "online"}:
        raise ValueError(f"Unknown protocol: {selected}")
    return {
        "version": 4, "name": selected, "requested": requested,
        "task_declaration": task.meta.get("network"),
        "network": "internal-bridge" if selected == "local-only" else "egress",
        "allowed_tools": sorted(LOCAL_TOOLS | (NETWORK_TOOLS if selected == "online" else set())),
    }
