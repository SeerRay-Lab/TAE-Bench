"""Exact string statistics, substring/regex search with positions, line ranges and diffs."""

import bisect
import collections
import difflib
import unicodedata
from typing import Annotated, Literal

import regex
from pydantic import Field

from teb_tools.core.errors import ToolError, require
from teb_tools.core.models import MODEL_REPOS, ModelSlot, pick_device, snapshot_path
from teb_tools.core.registry import tool
from teb_tools.core.workspace import resolve_path

MAX_TEXT_BYTES = 20_000_000
REGEX_TIMEOUT_S = 2.0
_CJK = regex.compile(r"\p{Han}")
_LATIN_WORD = regex.compile(r"[A-Za-z]+(?:['’-][A-Za-z]+)*")
_NUMBER = regex.compile(r"\d+(?:[.,]\d+)*")
_FLAG_MAP = {"IGNORECASE": regex.IGNORECASE, "MULTILINE": regex.MULTILINE, "DOTALL": regex.DOTALL,
             "VERBOSE": regex.VERBOSE}


def _load_text(text: str | None, path: str | None, encoding: str) -> tuple[str, str]:
    require((text is None) != (path is None), "provide exactly one of text or path")
    if text is not None:
        return text, "inline"
    file_path = resolve_path(path)
    require(file_path.stat().st_size <= MAX_TEXT_BYTES, f"file larger than {MAX_TEXT_BYTES} bytes")
    raw = file_path.read_bytes()
    try:
        return raw.decode(encoding), path
    except (UnicodeDecodeError, LookupError):
        for fallback in ("utf-8-sig", "gb18030", "utf-16"):
            try:
                return raw.decode(fallback), path
            except UnicodeDecodeError:
                continue
    raise ToolError("UNSUPPORTED_FORMAT", f"cannot decode {path} as text (use the document tool for PDF/DOCX)")


class _LineIndex:
    def __init__(self, text: str):
        self.starts = [0] + [i + 1 for i, ch in enumerate(text) if ch == "\n"]

    def locate(self, offset: int) -> tuple[int, int]:
        line = bisect.bisect_right(self.starts, offset)
        return line, offset - self.starts[line - 1] + 1


def _context(text: str, start: int, end: int, width: int = 30) -> str:
    return text[max(0, start - width):min(len(text), end + width)].replace("\n", "⏎")


@tool("text_stats", """
Exact text statistics and search on inline text or a UTF-8/GB18030 text file in the workspace.
ops:
- count: characters, characters without whitespace, CJK characters, Latin letters, digits, punctuation,
  whitespace, lines, Latin words, numbers, UTF-8 bytes, and jieba-segmented Chinese words.
- count_substring: occurrences of `query` (optionally case-insensitive / overlapping) with line:column positions.
- regex: find matches of `pattern` with positions and groups (flags IGNORECASE, MULTILINE, DOTALL, VERBOSE).
- frequency: top_k most frequent characters, CJK characters, Latin words or jieba words.
- lines: return lines start_line..end_line (1-based, inclusive).
- compare: character-level differences between the text and `other_text`/`other_path`.
- typos: find suspected misspellings without a reference text — Chinese wrong characters (错别字) via a MacBERT
  spelling-correction model, English words via dictionary; each with position, suggestion and confidence
  (model estimate: check context before accepting).
""")
def text_stats(
    op: Annotated[Literal["count", "count_substring", "regex", "frequency", "lines", "compare", "typos"], Field(description="Operation")],
    text: Annotated[str | None, Field(description="Inline text (mutually exclusive with path)")] = None,
    path: Annotated[str | None, Field(description="Workspace text file")] = None,
    query: Annotated[str | None, Field(description="count_substring: literal substring")] = None,
    pattern: Annotated[str | None, Field(description="regex: pattern (Python `regex` syntax, \\p{Han} supported)")] = None,
    flags: Annotated[list[Literal["IGNORECASE", "MULTILINE", "DOTALL", "VERBOSE"]] | None,
                     Field(description="regex flags")] = None,
    case_sensitive: bool = True,
    overlapping: bool = False,
    unit: Annotated[Literal["char", "cjk_char", "latin_word", "jieba_word"], Field(description="frequency unit")] = "char",
    top_k: Annotated[int, Field(ge=1, le=500)] = 20,
    start_line: Annotated[int, Field(ge=1)] = 1,
    end_line: Annotated[int | None, Field(ge=1)] = None,
    other_text: str | None = None,
    other_path: str | None = None,
    limit: Annotated[int, Field(ge=1, le=2000, description="Max positions/matches returned")] = 100,
    min_confidence: Annotated[float, Field(ge=0, le=1, description="typos: minimum model probability for a Chinese correction")] = 0.5,
    encoding: str = "utf-8",
) -> dict:
    body, source = _load_text(text, path, encoding)

    if op == "count":
        import jieba

        categories = collections.Counter(unicodedata.category(ch)[0] for ch in body)
        words_cn = [w for w in jieba.lcut(body) if w.strip() and _CJK.search(w)]
        return {
            "source": source,
            "chars": len(body),
            "chars_no_whitespace": sum(1 for ch in body if not ch.isspace()),
            "cjk_chars": len(_CJK.findall(body)),
            "latin_letters": sum(1 for ch in body if ch.isascii() and ch.isalpha()),
            "digits": sum(1 for ch in body if ch.isdigit()),
            "punctuation": categories.get("P", 0),
            "whitespace": sum(1 for ch in body if ch.isspace()),
            "lines": body.count("\n") + (1 if body and not body.endswith("\n") else 0),
            "latin_words": len(_LATIN_WORD.findall(body)),
            "numbers": len(_NUMBER.findall(body)),
            "chinese_words_jieba": len(words_cn),
            "utf8_bytes": len(body.encode("utf-8")),
        }

    if op == "count_substring":
        require(bool(query), "count_substring needs a non-empty query")
        haystack, needle = (body, query) if case_sensitive else (body.casefold(), query.casefold())
        if len(haystack) != len(body):  # casefold can change length (ß -> ss); fall back to regex
            matches = [m.span() for m in regex.finditer(regex.escape(query), body, regex.IGNORECASE,
                                                       overlapped=overlapping)]
        else:
            matches, pos = [], haystack.find(needle)
            while pos != -1:
                matches.append((pos, pos + len(needle)))
                pos = haystack.find(needle, pos + (1 if overlapping else len(needle)))
        index = _LineIndex(body)
        return {
            "source": source, "query": query, "count": len(matches),
            "positions": [{"offset": s, "line": index.locate(s)[0], "column": index.locate(s)[1],
                           "context": _context(body, s, e)} for s, e in matches[:limit]],
            "truncated": len(matches) > limit,
        }

    if op == "regex":
        require(bool(pattern), "regex needs a pattern")
        compiled_flags = 0
        for name in flags or []:
            compiled_flags |= _FLAG_MAP[name]
        try:
            compiled = regex.compile(pattern, compiled_flags)
        except regex.error as exc:
            raise ToolError("INVALID_ARGS", f"invalid regex: {exc}") from exc
        index = _LineIndex(body)
        matches, total = [], 0
        try:
            for m in compiled.finditer(body, overlapped=overlapping, timeout=REGEX_TIMEOUT_S):
                total += 1
                if len(matches) < limit:
                    line, column = index.locate(m.start())
                    matches.append({"match": m.group(0), "offset": m.start(), "line": line, "column": column,
                                    "groups": list(m.groups()), "named": m.groupdict() or None})
        except TimeoutError as exc:
            raise ToolError("EXEC_TIMEOUT", f"regex exceeded {REGEX_TIMEOUT_S}s (catastrophic backtracking?)") from exc
        return {"source": source, "pattern": pattern, "count": total, "matches": matches, "truncated": total > limit}

    if op == "frequency":
        if unit == "char":
            items = [ch for ch in body if not ch.isspace()]
        elif unit == "cjk_char":
            items = _CJK.findall(body)
        elif unit == "latin_word":
            items = [w.lower() for w in _LATIN_WORD.findall(body)]
        else:
            import jieba

            items = [w for w in jieba.lcut(body) if w.strip() and not unicodedata.category(w[0]).startswith("P")]
        counter = collections.Counter(items)
        return {"source": source, "unit": unit, "total": len(items), "distinct": len(counter),
                "top": [{"item": k, "count": v} for k, v in counter.most_common(top_k)]}

    if op == "lines":
        lines = body.splitlines()
        last = min(end_line or start_line + 199, len(lines), start_line + 1999)
        require(start_line <= max(len(lines), 1), f"start_line {start_line} beyond {len(lines)} lines")
        return {"source": source, "total_lines": len(lines), "start_line": start_line, "end_line": last,
                "lines": [{"n": i, "text": lines[i - 1]} for i in range(start_line, last + 1)]}

    if op == "compare":
        other, other_source = _load_text(other_text, other_path, encoding)
        matcher = difflib.SequenceMatcher(None, body, other, autojunk=False)
        index = _LineIndex(body)
        changes = []
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                continue
            line, column = index.locate(min(i1, max(len(body) - 1, 0)))
            changes.append({"type": tag, "offset": i1, "line": line, "column": column,
                            "original": body[i1:i2], "other": other[j1:j2], "context": _context(body, i1, i2)})
        return {"source": source, "other_source": other_source, "similarity": round(matcher.ratio(), 6),
                "change_count": len(changes), "changes": changes[:limit], "truncated": len(changes) > limit}

    if op == "typos":
        index = _LineIndex(body)
        found = _chinese_typos(body, min_confidence) + _english_typos(body)
        found.sort(key=lambda t: t["offset"])
        for item in found:
            item["line"], item["column"] = index.locate(item["offset"])
            item["context"] = _context(body, item["offset"], item["offset"] + len(item["original"]))
        return {"source": source, "typo_count": len(found), "typos": found[:limit], "truncated": len(found) > limit,
                "chinese_model": MODEL_REPOS["text_typos"], "english_checker": "pyspellchecker (en dictionary)",
                "min_confidence": min_confidence}

    raise ToolError("INVALID_ARGS", f"unknown op {op}")


def _load_csc():
    import torch
    from transformers import AutoTokenizer, BertForMaskedLM

    path = snapshot_path(MODEL_REPOS["text_typos"])
    device = pick_device(1500)
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = BertForMaskedLM.from_pretrained(path).to(device).eval()
    return tokenizer, model, device, torch


CSC = ModelSlot(_load_csc, name="text_typos", backend="torch",
               describe=lambda value: {"device": value[2]})
_SENTENCE_END = regex.compile(r"[。！？；!?;\n]")
CSC_WINDOW = 150


def _windows(text: str) -> list[tuple[int, int]]:
    """Split into sentence-aligned windows of at most CSC_WINDOW characters."""
    spans, window_start, last = [], 0, 0
    for boundary in [m.end() for m in _SENTENCE_END.finditer(text)] + [len(text)]:
        if boundary <= last:
            continue
        if boundary - window_start > CSC_WINDOW and last > window_start:
            spans.append((window_start, last))  # close the window before this sentence overflows it
            window_start = last
        while boundary - window_start > CSC_WINDOW:  # a single over-long sentence is cut hard
            spans.append((window_start, window_start + CSC_WINDOW))
            window_start += CSC_WINDOW
        last = boundary
    if last > window_start:
        spans.append((window_start, last))
    return spans


def _chinese_typos(body: str, min_confidence: float) -> list[dict]:
    """Chinese spelling check (MacBERT CSC): a Han character the model confidently replaces is a suspected typo."""
    if not _CJK.search(body):
        return []
    tokenizer, model, device, torch = CSC.get()
    found = []
    for start, end in _windows(body):
        chars = list(body[start:end])
        if not any(_CJK.match(ch) for ch in chars):
            continue
        encoded = tokenizer(chars, is_split_into_words=True, return_tensors="pt", truncation=True, max_length=512)
        with CSC.run_lock, torch.inference_mode():
            probs = model(**encoded.to(device)).logits[0].softmax(-1)
        seen = set()
        for position, word_id in enumerate(encoded.word_ids()):
            if word_id is None or word_id in seen:
                continue
            seen.add(word_id)
            original = chars[word_id]
            if not _CJK.match(original):
                continue
            best = int(probs[position].argmax())
            suggestion = tokenizer.convert_ids_to_tokens(best)
            confidence = float(probs[position, best])
            if suggestion != original and len(suggestion) == 1 and _CJK.match(suggestion) and confidence >= min_confidence:
                original_id = tokenizer.convert_tokens_to_ids(original)
                found.append({"offset": start + word_id, "original": original, "suggestion": suggestion,
                              "language": "zh", "confidence": round(confidence, 4),
                              "original_prob": round(float(probs[position, original_id]), 4)})
    return found


def _english_typos(body: str) -> list[dict]:
    """Dictionary spell check for lowercase Latin words (capitalised words are skipped as likely names)."""
    from spellchecker import SpellChecker

    checker = SpellChecker(language="en")
    found = []
    for match in _LATIN_WORD.finditer(body):
        word = match.group(0)
        if len(word) < 3 or not word.islower():
            continue
        if checker.unknown([word]):
            suggestion = checker.correction(word)
            found.append({"offset": match.start(), "original": word, "suggestion": suggestion, "language": "en",
                          "confidence": None, "candidates": sorted(checker.candidates(word) or [])[:5]})
    return found
