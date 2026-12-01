"""Helpers for rule_check scripts that must recognise a unit whatever tool revealed it (rule R5: match content, not a
tool's rendering). A rule script in gold/<task>/rules_v6/ imports them through its folder's _cover.py shim:

    from _cover import seen, any_snippet, all_tokens

All matching is on the step's output (read-tool framing removed) with whitespace dropped, like answer_match.
"""

import json
import re


def _output(step: dict) -> str:
    output = step.get("output") or ""
    if step.get("tool") == "read":
        output = re.sub(r"(?m)^\d+: ", "", output)
        output = re.sub(r"\((?:End of file|Showing|Output capped)[^)]*\)|\(\d+ entries\)", "", output)
    return output


def _squash(text: str) -> str:
    return re.sub(r"\s+", "", text)


def seen(step: dict) -> str:
    """The step's output, whitespace removed."""
    return _squash(_output(step))


def args_text(step: dict) -> str:
    return json.dumps(step.get("args"), ensure_ascii=False)


def any_snippet(step: dict, snippets: list[str]) -> bool:
    """True when the output contains any of the snippets (several fingerprints of one page / section)."""
    out = seen(step)
    return any(_squash(s) in out for s in snippets if _squash(s))


def all_tokens(step: dict, tokens: list[str], need: float = 1.0) -> bool:
    """True when at least `need` (fraction) of the tokens occur in the output as whole identifiers, e.g. the column
    names of a table, whether shown as CREATE TABLE, PRAGMA rows, a header line or a pandas repr."""
    out = _output(step)
    hits = sum(1 for t in tokens if re.search(rf"(?<![A-Za-z0-9_]){re.escape(t)}(?![A-Za-z0-9_])", out))
    return bool(tokens) and hits >= need * len(tokens)


def mentions(step: dict, name: str) -> bool:
    """The step names this file / record in its arguments or output."""
    return name in args_text(step) or name in (step.get("output") or "")
