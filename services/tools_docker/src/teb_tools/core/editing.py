"""String replacement for the edit tool, ported from opencode 1.18.31 (packages/opencode/src/tool/edit.ts).

Replacers are tried in order; each yields candidate spans of `content` that should be treated as `find`.
The first candidate that occurs exactly once is replaced (or every occurrence with replace_all).
"""

import re
from collections.abc import Callable, Iterator

from teb_tools.core.errors import ToolError

SINGLE_CANDIDATE_SIMILARITY_THRESHOLD = 0.65
MULTIPLE_CANDIDATES_SIMILARITY_THRESHOLD = 0.65

Replacer = Callable[[str, str], Iterator[str]]


def levenshtein(a: str, b: str) -> int:
    if not a or not b:
        return max(len(a), len(b))
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def _span(lines: list[str], start: int, end: int) -> tuple[int, int]:
    """Character offsets of lines[start..end] (inclusive) in "\n".join(lines)."""
    begin = sum(len(lines[k]) + 1 for k in range(start))
    finish = begin + sum(len(lines[k]) for k in range(start, end + 1)) + (end - start)
    return begin, finish


def simple(_content: str, find: str) -> Iterator[str]:
    yield find


def line_trimmed(content: str, find: str) -> Iterator[str]:
    original = content.split("\n")
    search = find.split("\n")
    if search and search[-1] == "":
        search.pop()
    for i in range(len(original) - len(search) + 1):
        if all(original[i + j].strip() == search[j].strip() for j in range(len(search))):
            begin, finish = _span(original, i, i + len(search) - 1)
            yield content[begin:finish]


def _middle_similarity(original: list[str], search: list[str], start: int, end: int, average: bool) -> float:
    block_size = end - start + 1
    lines_to_check = min(len(search) - 2, block_size - 2)
    if lines_to_check <= 0:
        return 1.0
    similarity = 0.0
    for j in range(1, min(len(search) - 1, block_size - 1)):
        a, b = original[start + j].strip(), search[j].strip()
        longest = max(len(a), len(b))
        if longest == 0:
            continue
        if average:
            similarity += 1 - levenshtein(a, b) / longest
        else:
            similarity += (1 - levenshtein(a, b) / longest) / lines_to_check
            if similarity >= SINGLE_CANDIDATE_SIMILARITY_THRESHOLD:
                break
    return similarity / lines_to_check if average else similarity


def block_anchor(content: str, find: str) -> Iterator[str]:
    original = content.split("\n")
    search = find.split("\n")
    if len(search) < 3:
        return
    if search[-1] == "":
        search.pop()
    first, last = search[0].strip(), search[-1].strip()
    max_delta = max(1, int(len(search) * 0.25))
    candidates = []
    for i, line in enumerate(original):
        if line.strip() != first:
            continue
        for j in range(i + 2, len(original)):
            if original[j].strip() == last:
                if abs((j - i + 1) - len(search)) <= max_delta:
                    candidates.append((i, j))
                break
    if not candidates:
        return
    if len(candidates) == 1:
        start, end = candidates[0]
        if _middle_similarity(original, search, start, end, average=False) >= SINGLE_CANDIDATE_SIMILARITY_THRESHOLD:
            begin, finish = _span(original, start, end)
            yield content[begin:finish]
        return
    best, best_score = None, -1.0
    for start, end in candidates:
        score = _middle_similarity(original, search, start, end, average=True)
        if score > best_score:
            best, best_score = (start, end), score
    if best and best_score >= MULTIPLE_CANDIDATES_SIMILARITY_THRESHOLD:
        begin, finish = _span(original, *best)
        yield content[begin:finish]


def whitespace_normalized(content: str, find: str) -> Iterator[str]:
    def norm(text: str) -> str:
        return re.sub(r"\s+", " ", text).strip()

    normalized_find = norm(find)
    lines = content.split("\n")
    for line in lines:
        if norm(line) == normalized_find:
            yield line
        elif normalized_find and normalized_find in norm(line):
            words = find.strip().split()
            if words:
                match = re.search(r"\s+".join(re.escape(w) for w in words), line)
                if match:
                    yield match.group(0)
    find_lines = find.split("\n")
    if len(find_lines) > 1:
        for i in range(len(lines) - len(find_lines) + 1):
            block = "\n".join(lines[i:i + len(find_lines)])
            if norm(block) == normalized_find:
                yield block


def indentation_flexible(content: str, find: str) -> Iterator[str]:
    def dedent(text: str) -> str:
        lines = text.split("\n")
        non_empty = [line for line in lines if line.strip()]
        if not non_empty:
            return text
        indent = min(len(line) - len(line.lstrip()) for line in non_empty)
        return "\n".join(line if not line.strip() else line[indent:] for line in lines)

    normalized_find = dedent(find)
    content_lines = content.split("\n")
    find_lines = find.split("\n")
    for i in range(len(content_lines) - len(find_lines) + 1):
        block = "\n".join(content_lines[i:i + len(find_lines)])
        if dedent(block) == normalized_find:
            yield block


_ESCAPES = {"n": "\n", "t": "\t", "r": "\r", "'": "'", '"': '"', "`": "`", "\\": "\\", "\n": "\n", "$": "$"}


def escape_normalized(content: str, find: str) -> Iterator[str]:
    def unescape(text: str) -> str:
        return re.sub(r"\\(n|t|r|'|\"|`|\\|\n|\$)", lambda m: _ESCAPES[m.group(1)], text)

    unescaped = unescape(find)
    if unescaped in content:
        yield unescaped
    lines = content.split("\n")
    find_lines = unescaped.split("\n")
    for i in range(len(lines) - len(find_lines) + 1):
        block = "\n".join(lines[i:i + len(find_lines)])
        if unescape(block) == unescaped:
            yield block


def multi_occurrence(content: str, find: str) -> Iterator[str]:
    start = 0
    while find:
        index = content.find(find, start)
        if index == -1:
            break
        yield find
        start = index + len(find)


def trimmed_boundary(content: str, find: str) -> Iterator[str]:
    trimmed = find.strip()
    if trimmed == find:
        return
    if trimmed in content:
        yield trimmed
    lines = content.split("\n")
    find_lines = find.split("\n")
    for i in range(len(lines) - len(find_lines) + 1):
        block = "\n".join(lines[i:i + len(find_lines)])
        if block.strip() == trimmed:
            yield block


def context_aware(content: str, find: str) -> Iterator[str]:
    find_lines = find.split("\n")
    if len(find_lines) < 3:
        return
    if find_lines[-1] == "":
        find_lines.pop()
    content_lines = content.split("\n")
    first, last = find_lines[0].strip(), find_lines[-1].strip()
    for i, line in enumerate(content_lines):
        if line.strip() != first:
            continue
        for j in range(i + 2, len(content_lines)):
            if content_lines[j].strip() == last:
                block_lines = content_lines[i:j + 1]
                if len(block_lines) == len(find_lines):
                    matching = total = 0
                    for k in range(1, len(block_lines) - 1):
                        a, b = block_lines[k].strip(), find_lines[k].strip()
                        if a or b:
                            total += 1
                            matching += a == b
                    if total == 0 or matching / total >= 0.5:
                        yield "\n".join(block_lines)
                        break
                break


REPLACERS: list[Replacer] = [simple, line_trimmed, block_anchor, whitespace_normalized, indentation_flexible,
                             escape_normalized, trimmed_boundary, context_aware, multi_occurrence]


def _disproportionate(search: str, old: str) -> bool:
    old_lines, search_lines = len(old.split("\n")), len(search.split("\n"))
    if search_lines >= max(old_lines + 3, old_lines * 2):
        return True
    if old_lines == 1:
        return False
    return len(search.strip()) > max(len(old.strip()) + 500, len(old.strip()) * 4)


def replace(content: str, old: str, new: str, replace_all: bool = False) -> tuple[str, int]:
    """Return (new_content, replacements). Raises ToolError with opencode's messages."""
    if old == new:
        raise ToolError("INVALID_ARGS", "No changes to apply: old_string and new_string are identical.")
    if old == "":
        raise ToolError("INVALID_ARGS", "old_string cannot be empty when editing an existing file. Provide the exact "
                                        "text to replace, or use write for an intentional full-file replacement.")
    not_found = True
    for replacer in REPLACERS:
        for search in replacer(content, old):
            index = content.find(search)
            if index == -1 or search == "":
                continue
            not_found = False
            if _disproportionate(search, old):
                raise ToolError("EDIT_NO_MATCH", "Refusing replacement because the matched span is much larger than "
                                                 "old_string. Re-read the file and provide the full exact old_string.")
            if replace_all:
                return content.replace(search, new), content.count(search)
            if index != content.rfind(search):
                continue
            return content[:index] + new + content[index + len(search):], 1
    if not_found:
        raise ToolError("EDIT_NO_MATCH", "Could not find old_string in the file. It must match exactly, including "
                                         "whitespace, indentation, and line endings.")
    raise ToolError("EDIT_MULTIPLE_MATCHES", "Found multiple matches for old_string. Provide more surrounding context "
                                             "to make the match unique, or set replace_all.")
