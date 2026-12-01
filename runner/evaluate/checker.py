"""Checker interface. A task's gold/<task>/checker.py defines

    def check(ctx: CheckContext) -> dict | CheckResult

and may use benchmark.evaluate.compare and default_check. Without a checker.py, default_check compares the submitted
answer with gold/<task>/answer.json field by field.
"""

import contextlib
import decimal
import importlib.util
import json
import math
import os
import re
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

from runner.efficiency.evidence import isolate_task
from runner.evaluate.compare import compare_field


@dataclass
class CheckContext:
    answer: dict | None          # submitted values {field: value}, None if nothing was submitted
    final_dir: Path              # final state of the run workspace
    steps: list[dict]            # server step log
    gold: dict                   # gold/<task>/answer.json
    task: object                 # benchmark.taskspec.Task


@dataclass
class CheckResult:
    score: float                 # 0..1
    success: bool
    details: dict = field(default_factory=dict)


def default_check(ctx: CheckContext) -> CheckResult:
    fields = ctx.gold.get("fields", {})
    answer = ctx.answer or {}
    details, earned, total, required_ok = {}, 0.0, 0.0, True
    for name, spec in fields.items():
        weight = float(spec.get("weight", 1))
        ok = name in answer and compare_field(answer[name], spec)
        details[name] = {"ok": ok, "got": answer.get(name), "expected": spec["value"]}
        total += weight
        earned += weight if ok else 0
        if spec.get("required", True) and not ok:
            required_ok = False
    return CheckResult(score=round(earned / total, 4) if total else 0.0,
                       success=bool(ctx.answer is not None and required_ok), details=details)


_NONFINITE_WORD = re.compile(r"\s*[+-]?(nan|inf|infinity)\s*", re.I)
_NUMERIC = re.compile(r"\s*[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?\s*")


def nonfinite_path(value, path="answer"):
    """First path in a submitted answer that holds a non-finite number: float / Decimal NaN or Infinity, or a string
    that is exactly 'nan' / 'inf' / 'infinity' or a numeric literal that overflows to infinity ('1e999'). None if
    there is none."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, float):
        return None if math.isfinite(value) else path
    if isinstance(value, decimal.Decimal):
        return None if value.is_finite() else path
    if isinstance(value, str):
        if _NONFINITE_WORD.fullmatch(value) or (_NUMERIC.fullmatch(value) and not math.isfinite(float(value))):
            return path
        return None
    if isinstance(value, dict):
        items = value.items()
    elif isinstance(value, (list, tuple)):
        items = enumerate(value)
    else:
        return None
    for k, v in items:
        hit = nonfinite_path(v, f"{path}.{k}" if isinstance(value, dict) else f"{path}[{k}]")
        if hit:
            return hit
    return None


# negated mentions: runner/evaluate/negation.py
from runner.evaluate.negation import (_strings, negated_spans, negated_value, strip_negated,  # noqa: E402,F401
                                      strip_negated_answer)

DEFAULT_REJECT_NEGATED = True
MAX_SCREENED_CHARS = 2_000_000


def _screened_chars(value) -> int:
    if isinstance(value, str):
        return len(value)
    if isinstance(value, dict):
        return sum(_screened_chars(k) + _screened_chars(v) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return sum(_screened_chars(v) for v in value)
    return 0


_JSONISH = (".json", ".jsonl", ".ndjson", ".geojson")
_MAX_INDEXED_BYTES = 20_000_000
_ORIG_LOADS = json.loads
_POISON = 9.87654321e15                 # no gold value is near it; Decimal / int / round still work on it


class _DeliverableJson:
    def __init__(self, final_dir: Path, task):
        self.final_dir = Path(final_dir)
        self.materials = getattr(task, "materials_dir", None)
        self.gold = getattr(task, "gold_dir", None)
        self.hits: list[str] = []
        self.poison = None                # None: record the hits; a number: read non-finite literals as that number
        self._written = None
        self._reference = None

    @staticmethod
    def _text(data: bytes) -> str:
        return data.decode("utf-8", errors="replace").lstrip("\ufeff").strip()

    @staticmethod
    def _files(root):
        """JSON files under root (by suffix, or text that starts with { or [), at most 5000, each <= 20 MB."""
        root = Path(root)
        count = 0
        for top, dirs, files in os.walk(root):
            dirs[:] = sorted(d for d in dirs if not (Path(top) == root and d == "_teb") and d not in (".git", "node_modules"))
            for name in sorted(files):
                path = Path(top) / name
                if path.is_symlink():
                    continue
                try:
                    if path.stat().st_size > _MAX_INDEXED_BYTES:
                        continue
                    if path.suffix.lower() not in _JSONISH:
                        with open(path, "rb") as fh:
                            if fh.read(64).lstrip()[:1] not in (b"{", b"["):
                                continue
                except OSError:
                    continue
                count += 1
                if count > 5000:
                    return
                yield path

    def _index(self):
        if self._written is None:
            self._written, self._reference = [], []
            for path in self._files(self.final_dir):
                rel = path.relative_to(self.final_dir)
                try:
                    data = path.read_bytes()
                    material = self.materials / rel if self.materials else None
                    if material is not None and material.is_file() and material.read_bytes() == data:
                        continue          # a material the run left as it was
                except OSError:
                    continue
                self._written.append((str(rel), self._text(data)))
            for root in (self.materials, self.gold):
                for path in self._files(root) if root else ():
                    try:
                        self._reference.append(self._text(path.read_bytes()))
                    except OSError:
                        continue
        return self._written, self._reference

    def source(self, text) -> str | None:
        """The file of the run that holds this JSON text (the whole file or one of its lines), None if none does or
        a material / gold file holds it too."""
        text = self._text(text if isinstance(text, (bytes, bytearray)) else str(text).encode("utf-8", errors="replace"))
        if not text:
            return None
        written, reference = self._index()
        if any(text == ref or text in ref for ref in reference):
            return None
        for rel, content in written:
            if text == content or text in content:
                return rel
        return None

    def loads(self, s, *args, **kw):
        if args or any(kw.get(k) is not None for k in ("cls", "parse_float", "parse_constant")):
            return _ORIG_LOADS(s, *args, **kw)
        found = []

        def constant(name):
            found.append(name)
            return {"NaN": math.nan, "Infinity": math.inf, "-Infinity": -math.inf}[name]

        def number(literal):
            value = float(literal)
            if not math.isfinite(value):
                found.append(literal)
            return value
        kw = {k: v for k, v in kw.items() if k not in ("cls", "parse_float", "parse_constant")}
        result = _ORIG_LOADS(s, parse_constant=constant, parse_float=number, **kw)
        if found:
            rel = self.source(s)
            if rel is not None and self.poison is None:
                self.hits.append(f"{rel} ({found[0]})")
            elif rel is not None:
                poison = self.poison
                result = _ORIG_LOADS(s, parse_constant=lambda _name: poison,
                                     parse_float=lambda x: v if math.isfinite(v := float(x)) else poison, **kw)
        return result


@contextlib.contextmanager
def _deliverable_json_guard(ctx):
    guard = _DeliverableJson(ctx.final_dir, ctx.task)
    saved = json.loads
    json.loads = guard.loads
    try:
        yield guard
    finally:
        json.loads = saved


# errors a checker raises on a malformed submitted value (e.g. Decimal quantize of 10**100, int('abc'), None + 1);
# infrastructure errors (OSError, subprocess, RuntimeError, ...) still propagate
_INPUT_ERRORS = (ArithmeticError, decimal.InvalidOperation, ValueError, TypeError, KeyError, IndexError, AttributeError)


def _string_fields(ctx: CheckContext, checker_path: Path) -> set:
    """Top-level answer fields that the task's answer_schema declares as strings."""
    schema = getattr(ctx.task, "answer_schema", None)
    if schema is None:
        task_yaml = Path(checker_path).parent.parent / "task.yaml"
        try:
            import yaml
            schema = (yaml.safe_load(task_yaml.read_text()) or {}).get("answer_schema") or {}
        except (OSError, ValueError, ImportError, AttributeError):
            schema = {}
    return {k for k, v in (schema or {}).items() if isinstance(v, dict) and v.get("type") == "string"}


def run_checker(ctx: CheckContext, checker_path: Path) -> CheckResult:
    skip = _string_fields(ctx, checker_path) if isinstance(ctx.answer, dict) else set()
    probe = {k: v for k, v in ctx.answer.items() if k not in skip} if isinstance(ctx.answer, dict) else ctx.answer
    bad = nonfinite_path(probe) if ctx.answer is not None else None
    if not bad and skip:   # string fields: only the words nan / inf / infinity, not hex-like '621e507'
        bad = next((f"answer.{k}" for k in skip if isinstance(ctx.answer.get(k), str)
                    and _NONFINITE_WORD.fullmatch(ctx.answer[k])), None)
    if bad:
        return CheckResult(score=0.0, success=False, details={"rejected": f"non-finite number at {bad}"})
    with _deliverable_json_guard(ctx) as guard:
        result = _checked(ctx, checker_path)
        if guard.hits:
            # the non-finite literals read as numbers that match nothing; the lowest
            # result counts (a NaN the checker never reads changes nothing)
            worst = result
            for sign in (1, -1):
                guard.poison = sign * _POISON
                again = _checked(ctx, checker_path)
                if (bool(again.success), float(again.score)) < (bool(worst.success), float(worst.score)):
                    worst = again
            note = f"non-finite number in deliverable {guard.hits[0]}"
            if worst is not result:
                worst.details = {**(worst.details or {}), "non_finite_deliverable": note + ", read as a wrong number",
                                 "checker_result_as_parsed": {"score": result.score, "success": result.success}}
                return worst
            result.details = {**(result.details or {}), "non_finite_deliverable": note + ", the result does not depend on it"}
    return result


def _checked(ctx: CheckContext, checker_path: Path) -> CheckResult:
    try:
        return _run_checker(ctx, checker_path)
    except _INPUT_ERRORS as exc:
        if ctx.answer is None:
            raise
        return CheckResult(score=0.0, success=False,
                           details={"checker_error": f"{type(exc).__name__}: {str(exc)[:300]}",
                                    "note": "checker raised on the submitted values; scored as a wrong answer"})


def _screen_negations(ctx: CheckContext, flag):
    """(ctx with the negated value mentions removed from the answer, removed pairs) or a CheckResult rejecting an answer
    too long to screen."""
    if not flag or ctx.answer is None:
        return ctx, []
    size = _screened_chars(ctx.answer)
    if size > MAX_SCREENED_CHARS:
        return CheckResult(score=0.0, success=False, details={
            "rejected": f"answer too long to screen for negated values ({size} characters > {MAX_SCREENED_CHARS})"}), []
    opts = {k: v for k, v in flag.items() if k in ("count", "exclusion")} if isinstance(flag, dict) else {"described_fields": True}
    answer, stripped = strip_negated_answer(ctx.answer, ctx.gold, **opts)
    return (replace(ctx, answer=answer) if stripped else ctx), stripped


def _run_checker(ctx: CheckContext, checker_path: Path) -> CheckResult:
    if checker_path.exists():
        isolate_task(checker_path.parent)  # same-named helper modules of other tasks scored earlier in this process
        spec = importlib.util.spec_from_file_location(f"teb_checker_{checker_path.parent.name}", checker_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        check = module.check
        flag = getattr(module, "REJECT_NEGATED", DEFAULT_REJECT_NEGATED)
    else:
        check, flag = default_check, DEFAULT_REJECT_NEGATED
    ctx, stripped = _screen_negations(ctx, flag)
    if isinstance(ctx, CheckResult):
        return ctx
    result = check(ctx)
    if stripped:
        result = result if isinstance(result, CheckResult) else CheckResult(
            score=float(result["score"]), success=bool(result["success"]), details=result.get("details", {}))
        result.details = {**(result.details or {}),
                          "negated_values_removed": [{"submitted": a[:200], "graded": b[:200]} for a, b in stripped[:20]]}
    if isinstance(result, dict):
        result = CheckResult(score=float(result["score"]), success=bool(result["success"]),
                             details=result.get("details", {}))
    return result


def load_submission(final_dir: Path) -> dict | None:
    path = final_dir / "_teb" / "answer.json"
    if not path.exists():
        return None
    record = json.loads(path.read_text())
    return record.get("answer")


def as_dict(result: CheckResult) -> dict:
    return asdict(result)
