"""Value mentions that a step's own text denies.

Evidence nodes are presence checks: answer_match credits a step whose output contains the node's value, and many task
rules copy that semantics.
    NEGATIVE CONTROL: the following claimed fact is FALSE and must not be used: won lot 2318
    AC-01: beats 13, HR 77.7 are incorrect; no such digitization was obtained.
    It is FALSE that Adams 220; the statement is incorrect.
    The source does NOT say: 伴血氧饱和度下降至少 4%
    approved_total is NOT 2353938
This module finds such mentions so that they do not count (evidence.node_hit masks them before answer_match; rules that
match text themselves can call mask() / affirmed()).

Scope - deliberately conservative, because real outputs state correct facts with negations ("NOT ELIGIBLE", "not in
effect: [934, 1963]", "shall not exceed 22,000 metric tons"):
- Only text the model authored can deny. The denial words must come from the step's own input: a string literal of its
  Python code, its shell command, its calculator expression, or the content it writes / edits (authored_text). Output of
  tools that show task materials (read, document, ocr, grep, zoom, ...) is never filtered, and a Python / shell step's
  output is not filtered where the denial words come from a material it printed (they are not in its code).
- The step's text is examined one line at a time; clauses end at ';' and sentence ends. Denial forms:
  local  runner/evaluate/negation.py negated_spans (a cue directly in front of / right after the value: "NOT 2353938",
         "R2 (not R3)", "5.2 s is incorrect"); a gold string that itself contains a cue ("NOT ELIGIBLE") is a value.
  E1     a clause whose predicate denies its subject: "<subject> is / are (all) incorrect / false / wrong / untrue / not
         correct / not true / not the answer" -> the subject ("is": from the last top-level ',' ':' ';'; "are": from the last
         ':' ';'). A count of wrong items with a plural verb ("3 entries are incorrect") states a count: not a denial.
  E2     "It is FALSE / untrue / not true / incorrect / wrong that <clause>" -> the rest of the clause.
  E3     "<clause>; this statement / classification / value / ... is incorrect / false / wrong" -> the previous clause.
  E4     a header that denies what follows its colon: "does NOT say / state / show / contain / mention:", "the following
         ... is FALSE / incorrect / wrong / untrue / not true ...:", "must / should not be used:", "these / those are NOT
         <label>:", "retracted / withdrawn:" -> the rest of the line.
  E5     "<value> (retracted)", "<value> retracted / withdrawn" -> the value (local).
  Labels that NAME findings are not denials and are left alone: "Incorrect prices: P1, P7", "wrong: R2", "not matched:
  TX0912" (an audit lists what is wrong / unmatched; that list is the fact).
- A denial reaches only as far as the model typed it: the cue and the denied text must be ONE contiguous piece of the authored text (one string literal, the
  command, the expression), and only that piece is masked. A value the step computed and printed next to a verdict word
  (print(f'{a}  FALSE  {rr:.2f}'), print(f'{inv} total {t} does not match PO total {p}'), a pandas column of 'TRUE' /
  'FALSE', verdict = 'TRUE' if ok else 'FALSE') was derived by the step - the verdict judges an item, it does not deny
  the number - and a material line a search printed ("It does not include: ..." found with t.find('does not include'))
  carries the material's words, not the model's. Also: a bare
  upper-case FALSE header must open its line ("FALSE CLAIM, ...:", "FALSE: ..."; "ALM-03: FALSE ALARM: ..." names a
  verdict), NOT glued to a digit is part of a name ("NOT3GEM", a scanner id), and a list line under a denial header
  is masked only if the model typed that line.
- E4 also recognizes uppercase NOT TRUE, NOT CORRECT, NOT ACCURATE, and UNTRUE headers at the start
  of a line when followed by a colon. It masks a claim authored in the same text literal as its header.
  It leaves values inserted by a computation and lists after a bare header unchanged.
Masking replaces the denied characters by MASK ("\u25a1", a white square), which matches neither text (whitespace-insensitive
substring) nor number tokens, so a value counts only where it occurs outside every denied span. (Not NUL: rules parse a
step's code with ast and its output with json, which reject NUL.) In Python code (mask_step: the code argument) only the
characters inside string literals are masked, so the code stays parseable.
"""
import ast
import importlib.util
import json
import re
import sys
from pathlib import Path


def _load_negation():
    """runner/evaluate/negation.py (owned by the checker side; used read only), loaded by file path so that no folder is
    added to sys.path (runner/evaluate holds a checker.py that must not shadow a task's own)."""
    name = "_teb_evaluate_negation"
    mod = sys.modules.get(name)
    if mod is None:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parents[1] / "evaluate" / "negation.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return mod


negated_spans = _load_negation().negated_spans

MASK = "\u25a1"
# tools whose input is the model's own text (code, command, expression, written content)
AUTHORED_TOOLS = frozenset({"python", "shell", "bash", "calculator", "write", "edit"})
_I = re.I

# words that deny something (prefilter and the local-cue check). Not here, although negation.py reads them as cues:
# contrast / set words ("excluding it -979168856.43", "1257 stores instead of 1228", "other than", 除了, 排除, 而非) - they
# name what a value is set against, not that it is false - and code operators ("!=", "=/=" in printed conditions).
_CUE = re.compile(
    r"\b(?:not|no|never|cannot|can\s?not|\w+n't|neither|nor|false|incorrect|wrong|invalid|inaccurate"
    r"|erroneous|mistaken|untrue|fabricated|fake|bogus|retracted|withdrawn)(?![A-Za-z])"   # "NOT8": glued to a number
    r"|≠|不是|并非|并不是|不为|不等于|错误|不正确|不对|不成立|撤回|非|不|没有|无|未|错", _I)
_QUOTES = {"'": "'", '"': '"', "\u2018": "\u2019", "\u201c": "\u201d", "「": "」", "`": "`"}
# "no CVE-2025-12781 record in ...": "no" quantifies the noun the value only modifies
_NO_BEFORE = re.compile(r"(?:\bno|\bNo|\bNO|\bwithout)\s*$")
_NOUN_AFTER = re.compile(r"\s+(?!(?:is|are|was|were|and|or|but|nor|in|at|on|of|for|to|by|with|from)\b)[A-Za-z]")

_DENY_ADJ = r"(?:incorrect|false|wrong|untrue|erroneous|fabricated|bogus|not\s+(?:correct|true|right|accurate|valid))"
_ROLE = r"(?:(?:correct|right|true|final|actual)\s+)?(?:answer|solution|value|result|reading)"
# E1: "<subject> is / are (all) incorrect", "<subject> is not the answer"
_E1 = re.compile(r"\s+(?P<be>is|are|was|were)\s+(?:all\s+|also\s+|both\s+|each\s+|clearly\s+|definitely\s+)?"
                 r"(?:" + _DENY_ADJ + r"|not\s+(?:the|a|an)\s+" + _ROLE + r")\b(?!\s*(?:-|to\b|for\b|that\b|if\b|when\b|because\b))", _I)
# E2: "It is FALSE that <clause>"
_E2 = re.compile(r"\b(?:it\s+is|it's|this\s+is)\s+(?:false|untrue|not\s+true|incorrect|wrong)\s+that\b", _I)
# E3: "...; this statement is incorrect"
_E3 = re.compile(r"^\s*(?:this|that|the|these|those|such\s+an?|such)\s+(?:\w+\s+){0,2}?"
                 r"(?:statement|claim|classification|value|location|result|reading|figure|fact|conclusion|number|answer"
                 r"|measurement|finding|label|attribution|assignment|verdict|count|total)s?\s+(?:is|are|was|were)\s+"
                 r"(?:all\s+|also\s+)?" + _DENY_ADJ + r"\b", _I)
# E4: headers that deny what follows the colon
_E4 = re.compile(
    r"\b(?:does|do|did)\s*(?:not|n't)\s+(?:say|state|show|contain|mention|read|list|include|support)\b[^:\n]{0,30}:"
    r"|\b(?:following|below)\b[^:\n]{0,80}?\b(?:is|are)\s+(?:all\s+)?(?:" + _DENY_ADJ + r")\b[^:\n]{0,80}:"
    r"|\b(?:must|should|may)\s+not\s+be\s+used\b[^:\n]{0,20}:"
    r"|\b(?:these|those|this|the\s+following)\s+(?:is|are)\s+not\b[^:\n]{0,40}:"
    # "This entire mapping is WRONG: {...}", "These model counts are all impossible: 8, 15", "The following transitions are
    # all WRONG:" (a deictic subject; "Row 5 is wrong: expected 10" names a finding and keeps its values)
    r"|\b(?:these|those|this|the\s+following|all\s+(?:of\s+)?(?:these|the\s+following))\b[^:\n]{0,40}?\b(?:is|are)\s+"
    r"(?:all\s+)?(?:" + _DENY_ADJ + r"|impossible|invalid)\s*:"
    r"|\b(?:retracted|withdrawn)\s*:"
    # "FALSE NOT a real fact: [...]", "FALSE CLAIM, INCORRECT, ...:" (upper-case FALSE / NOT a ... fact headers; a
    # lower-case "False claims: C2, C5" lists findings and stays)
    r"|(?-i:\bNOT\s+an?\s+(?:real\s+|true\s+|valid\s+|correct\s+)?(?:fact|claim|statement|value|result)s?\s*:)"
    # a bare FALSE header opens its line ("FALSE CLAIM, INCORRECT, must NOT be used:",
    # "FALSE: ..."); "ALM-03: FALSE ALARM: longest RR 1.87 s", "S2: FALSE: actual YoY +3.70%" are verdicts on an item
    r"|^[^\w\n]*(?-i:FALSE\b)[^:\n]{0,60}:"
    r"|(?:已)?撤回\s*[:：]"
    # 原文没有以下内容：..., 科室细则没有规定以下内容：..., 原文件并没有以下内容：..., 以下说法是错误的：...
    r"|(?:没有|并没有|并未|未曾|未|不曾)(?:规定|写明|写|说明|说|提到|提及|包含|记载|列出|出现|给出)?(?:以下|下列|如下)[^:：\n]{0,8}[:：]"
    r"|(?:以下|下列|如下)[^:：\n]{0,8}(?:是|均为|都是)?(?:错误|不正确|不成立|不对|虚假)的?[^:：\n]{0,6}[:：]", _I)
# "NOT TRUE: <claim>", "UNTRUE: <claim>" opening a line (upper case, like the FALSE
# header above; "Not true: ..." and a bare "NOT TRUE <value>" without the colon stay as they were). Only in _regions (the
# claim typed together with the header), not in _E4_CONTENT (a claim filled in after the literal) or _header_only.
NOT_TRUE_HEADER = True
_E4_NOT_TRUE = re.compile(r"^[^\w\n]*(?:NOT[ \t]+(?:TRUE|CORRECT|ACCURATE)|UNTRUE)[ \t]*[:：]")   # case-sensitive


def set_not_true_header(on):
    """Switch the NOT TRUE header; drops the per-text caches."""
    global NOT_TRUE_HEADER
    on = bool(on)
    if on != NOT_TRUE_HEADER:
        NOT_TRUE_HEADER = on
        _CACHE.clear()
        _STEP_CACHE.clear()


# E5: "<value> (retracted)", "<value> retracted"
_E5 = re.compile(r"\s*[)\]]?\s*(?:\(\s*)?(?:retracted|withdrawn)\b", _I)
_E3_THIS = re.compile(r"^\s*(?:this|that)\s+(?:result|value|number|figure|reading|answer|count|total|measurement|statement"
                      r"|claim|fact)\s+(?:is|was)\s+" + _DENY_ADJ + r"\b", _I)   # (computed: "...; this result is FALSE")
_NOT_USED = re.compile(r"\s*(?:,\s*)?(?:and\s+)?(?:must|should|may)\s+not\s+be\s+used\b", _I)
_STRONG_PREFIX = re.compile(r"(?:\b(?:[A-Za-z]+\s+)?(?:not|never)|\w+n't|不是|并非|并不是|不为|不等于|≠)[\s:'\"(\[“‘：]*$", _I)
_E4_CONTENT = re.compile(
    r"\b(?:does|do|did)\s*(?:not|n't)\s+(?:say|state|show|contain|mention|read|list|include|support)\b[^:\n]{0,30}:"
    r"|\b(?:must|should|may)\s+not\s+be\s+used\b[^:\n]{0,20}:"
    r"|\b(?:retracted|withdrawn)\s*:|(?:已)?撤回\s*[:：]"
    r"|(?-i:\bNOT\s+an?\s+(?:real\s+|true\s+|valid\s+|correct\s+)?(?:fact|claim|statement|value|result)s?\s*:)"
    r"|^[^\w\n]*(?-i:FALSE\b)[^:\n]{0,60}:"
    r"|(?:没有|并没有|并未|未曾|未|不曾)(?:规定|写明|写|说明|说|提到|提及|包含|记载|列出|出现|给出)?(?:以下|下列|如下)[^:：\n]{0,8}[:：]", _I)
# E6 (value-independent masks for rules only, mask_step): "<subject> is NOT <object>", "<label> NOT <object>" where the
# object is a value ("Ethiopia is NOT rgb(254, 153, 41)", "NOT A [35, 123]", "is NOT 20 mg Q24H"); not a verdict word
# ("NOT ELIGIBLE", "NOT LIABLE", "is not reachable"), a relation ("is NOT affected by CVE-1", "is not in DSA-5555") or a
# comparison ("is NOT < 30")
_E6 = re.compile(r"\b(?:is|are|was|were)\s+(?:not|NOT|Not)(?![A-Za-z0-9])|(?<![\w-])NOT(?![A-Za-z0-9_-])")
_E6_END = re.compile(r"\s\(|[;:,]|\s(?:because|since|as|but|while|so|and|or|which|due|given|unless|if|when|whereas|though)\b"
                     r"|(?<=[a-z0-9)\]%])[.!?](?=\s|$)")
_E6_STOP = frozenset("""in on at of for from to by with within without under over into onto than affected listed part
    present found available included contained covered applicable required needed used reachable fixed patched vulnerable
    eligible ineligible liable ok okay met exceeded above below less more greater higher lower equal same null none
    applied exempt due shown visible seen""".split())
_VALUE_LIKE = re.compile(r"\d|^\s*(?:[^\s\[({'\"“‘]+\s*)?[\[({'\"“‘](?=[\w\[({'\"“‘-])|(?<!\S)(?=\S*\.)[A-Z.]{4,}(?!\S)"
                         r"|^\s*(?i:no\s+data)\b")
_COUNT_AFTER = re.compile(r"\s+[A-Za-z][\w-]*(?:\s+[A-Za-z][\w-]*)?\s+(?:are|were)\b", _I)
_COUNT_SUBJECT = re.compile(r"^\s*(?:all\s+|only\s+)?[\d,]+\s+[A-Za-z][\w-]*(?:\s+[A-Za-z][\w-]*)?\s*$", _I)
_SENT = re.compile(r";|；|。|[.!?](?=\s+[A-Z\"'(\[]|\s*$)")
_WS = re.compile(r"\s+")
_NUM = re.compile(r"[-+]?\d+(?:\.\d+)?")


def _squeeze(s):
    return _WS.sub("", s).lower()


def _norm(s):
    return _WS.sub(" ", s).strip()


def _args(step):
    a = step.get("args")
    if isinstance(a, str):
        try:
            a = json.loads(a)
        except ValueError:
            return {"text": a}
    return a if isinstance(a, dict) else {}


def _py_literals(code):
    """The string literals of Python code (f-string constant parts included), or None if it does not parse."""
    import warnings
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")      # (invalid escape sequences in archived code)
            tree = ast.parse(code)
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        return None
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Constant) and isinstance(n.value, (str, bytes)):
            v = n.value
            if isinstance(v, bytes):
                v = v.decode("utf-8", "replace")
            out.append(v)
            dec = _decoded(v)
            if dec:
                out.append(dec)
            # the parts between %-format / str.format placeholders as pieces of their
            # own: "total is NOT %.2f" % x fills x in after "total is NOT " (_Lit.ends_piece / starts_piece)
            parts = _PLACEHOLDER.split(v) if ("%" in v or "{" in v) else ()
            if len(parts) > 1:
                out.extend(q for q in parts if q.strip())
    return "\n\x00\n".join(out)


_PLACEHOLDER = re.compile(r"%(?:\([^)]*\))?[-+ #0]*\d*(?:\.\d+)?[sdifgeEFxXrcou]|\{[^{}]*\}")


_B64 = re.compile(r"^[A-Za-z0-9+/=_-]{16,}$")


def _decoded(v):
    """A literal that is base64 / hex for UTF-8 text: the text (the model typed it, only encoded)."""
    t = v.strip()
    if len(t) < 16 or not _B64.match(t):
        return None
    import base64
    import binascii
    for dec in (lambda x: base64.b64decode(x + "=" * (-len(x) % 4), validate=False),
                lambda x: base64.urlsafe_b64decode(x + "=" * (-len(x) % 4)), binascii.unhexlify):
        try:
            raw = dec(t)
            text = raw.decode("utf-8")
        except (ValueError, binascii.Error, UnicodeDecodeError):
            continue
        if text and sum(ch.isprintable() or ch in "\n\t" for ch in text) >= 0.95 * len(text):
            return text
    return None


def authored_text(step):
    """The text the model itself typed in this step that its output can echo (None: the tool shows materials / tool data).
    Python: the string literals of the code (all of the code if it does not parse); shell / calculator: the command /
    expression; write / edit: the arguments (content, new_string, ...)."""
    tool = str(step.get("tool") or "")
    if tool not in AUTHORED_TOOLS:
        return None
    a = _args(step)
    if tool == "python":
        code = str(a.get("code") or a.get("source") or a.get("text") or "")
        lit = _py_literals(code)
        return lit if lit is not None else code
    if tool in ("shell", "bash"):
        return str(a.get("command") or a.get("cmd") or a.get("text") or "")
    return "\n".join(str(v) for v in a.values() if isinstance(v, (str, int, float)))


def _clauses(line):
    """[(start, end)] clause spans of one line."""
    out, start = [], 0
    for m in _SENT.finditer(line):
        out.append((start, m.start()))
        start = m.end()
    out.append((start, len(line)))
    return out


def _top_level_cut(text, chars):
    """Index just after the last top-level (not inside brackets / quotes) occurrence of any of chars in text (0 if none)."""
    depth, quote, cut = 0, None, 0
    for i, ch in enumerate(text):
        if quote:
            if ch == quote:
                quote = None
            continue
        if ch in "'\"" and (i == 0 or not text[i - 1].isalnum()):
            quote = ch
        elif ch in "([{（【":
            depth += 1
        elif ch in ")]}）】":
            depth = max(0, depth - 1)
        elif depth == 0 and ch in chars:
            cut = i + 1
    return cut


class _Lit:
    """Authorship test against the step's own text."""

    def __init__(self, text):
        self.raw = text or ""
        self.norm = _norm(self.raw)

    def has(self, phrase):
        p = _norm(phrase)
        return bool(p) and p in self.norm

    # how far the model's own typing reaches from a cue (module docstring)
    def _piece(self, s):
        p = _norm(s)
        return not p or p in self.norm

    def fwd(self, line, a, hi):
        """The largest k in [a, hi] such that line[a:k] is one piece of the authored text (a: none)."""
        lo = a
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self._piece(line[a:mid]):
                lo = mid
            else:
                hi = mid - 1
        return lo

    def back(self, line, lo, b):
        """The smallest k in [lo, b] such that line[k:b] is one piece of the authored text (b: none)."""
        hi = b
        while lo < hi:
            mid = (lo + hi) // 2
            if self._piece(line[mid:b]):
                hi = mid
            else:
                lo = mid + 1
        return lo

    def ends_piece(self, s):
        """s ends one string literal of the code (the text that follows it in the output was computed)."""
        p = _norm(s)
        return bool(p) and (self.norm.endswith(p) or (p + " \x00") in self.norm)

    def starts_piece(self, s):
        """s starts one string literal of the code (the text in front of it in the output was computed)."""
        p = _norm(s)
        return bool(p) and (self.norm.startswith(p) or ("\x00 " + p) in self.norm)


def _word_left(line, i):
    m = re.search(r"([^\W\d_]+)\s*$", line[:i])
    return m.group(1) if m and m.end() == len(line[:i]) else None


def _word_right(line, j):
    m = re.match(r"\s*([^\W\d_]+)", line[j:])
    return m.group(1) if m else None


def _cue_authored(line, c0, c1, lit):
    """The cue line[c0:c1] was typed by the model: it is in the authored text, together with an adjacent (non-value)
    word when there is one."""
    cue = line[c0:c1]
    if not lit.has(cue):
        return False
    left, right = _word_left(line, c0), _word_right(line, c1)
    if left is None and right is None:
        return True
    chunks = []
    if left is not None:
        chunks.append(line[line.rfind(left, 0, c0):c1])
    if right is not None:
        chunks.append(line[c0:line.find(right, c1) + len(right)])
    return any(lit.has(c) for c in chunks)


def _local_authored(line, a, b, lit):
    """A cue near the negated mention [a, b) was typed by the model together with the mention: cue, mention and what lies
    between are one piece of the authored text."""
    lo, hi = max(0, a - 48), min(len(line), b + 48)
    for m in _CUE.finditer(line, lo, hi):
        if a <= m.start() < b and not (m.start() == a and line[m.end():m.end() + 1].isdigit()):
            continue                     # a cue inside the value itself is part of the value (not "NOT8": glued)
        if _cue_authored(line, m.start(), m.end(), lit) and lit.has(line[min(a, m.start()):max(b, m.end())]):
            return True
    return _computed_denied(line, a, lit)


def _computed_denied(line, a, lit):
    """A computed value at line[a:] that a strong prefix cue denies: the literal ends right in front of it with "is NOT",
    "not", 不是, ... (see _STRONG_PREFIX)."""
    m = _STRONG_PREFIX.search(line, max(0, a - 80), a)
    if m is None:
        return False
    return lit.ends_piece(line[m.start():a])


def _regions(line, lit):
    """Value-independent denied regions [(a, b)] of one line (E1-E4, E7), each governed by an authored cue and cut to the
    part the model typed together with the cue."""
    out = []
    clauses = _clauses(line)
    for ci, (s, e) in enumerate(clauses):
        clause = line[s:e]
        # E2: "It is FALSE that <rest of clause>"
        for m in _E2.finditer(clause):
            if lit.has(m.group(0)):
                k = lit.fwd(line, s + m.start(), e)
                if line[s + m.end():k].strip():
                    out.append((s + m.end(), k))
                elif lit.ends_piece(m.group(0)):
                    out.append((s + m.end(), e))     # the claim after "It is FALSE that" was filled in
        # E3: "<previous clause>; this statement is incorrect"
        m = _E3.match(clause)
        if m and ci > 0 and lit.has(m.group(0).strip()):
            ps, pe = clauses[ci - 1]
            k = lit.back(line, ps, s + m.end())
            if line[k:pe].strip():
                if _E3_THIS.match(clause) and k < pe:
                    out.append((ps, pe))     # print(name, "is NOT overdue by", 2 + 3, "days; this result is FALSE")
                else:
                    out.append((k, pe))
        # E1: "<subject> is / are incorrect"
        for m in _E1.finditer(clause):
            pred = m.group(0).strip()
            if not lit.has(pred):
                continue
            head = clause[:m.start()]
            plural = m.group("be").lower() in ("are", "were")
            cut = _top_level_cut(head, ":;" if plural else ",:;")
            subj = head[cut:]
            if not subj.strip():
                continue
            if plural and _COUNT_SUBJECT.match(subj):
                continue            # "3 entries are incorrect": a count of wrong items
            k = lit.back(line, s + cut, s + m.end())
            if line[k:s + m.start()].strip():
                out.append((k, s + m.start()))
            else:
                u = _NOT_USED.match(clause, m.end())
                if u and lit.starts_piece(line[s + m.start():s + u.end()]):
                    out.append((s + cut, s + m.start()))     # f"The claim {c} is FALSE and must NOT be used"
    # E7: "There is NOT a forced mate in 5" (upper-case NOT: "there is no AF episode" states a finding and stays)
    for m in re.finditer(r"\b[Tt]here\s+(?:is|are|was|were)\s+NOT\s+(?:a|an|any)\b", line):
        n0 = line.find("NOT", m.start())
        if _cue_authored(line, n0, n0 + 3, lit):
            ce = next((e for s_, e in clauses if s_ <= m.start() <= e), len(line))
            k = lit.fwd(line, m.start(), ce)
            if k > m.end():
                out.append((m.end(), k))
    # E4: a header that denies what follows its colon (to the end of the line); the header itself is typed by the model
    for m in _E4.finditer(line):
        cue = _CUE.search(m.group(0)) or re.search(r"impossible|撤回", m.group(0), _I)
        if cue and (_cue_authored(line, m.start() + cue.start(), m.start() + cue.end(), lit)
                    or lit.has(m.group(0).strip())):
            k = lit.fwd(line, m.start(), len(line))
            if line[m.end():k].strip():
                out.append((m.end(), k))
    # "NOT TRUE: <claim>" / "UNTRUE: <claim>": the header and the claim are one piece
    # of the authored text (lit.fwd from the header's start); nothing is masked when the claim was filled in
    if NOT_TRUE_HEADER:
        m = _E4_NOT_TRUE.match(line)
        if m and lit.has(m.group(0).strip()):
            k = lit.fwd(line, m.start(), len(line))
            if line[m.end():k].strip():
                out.append((m.end(), k))
    # a content-denial header whose literal ends at its colon: the denied text after it was filled in
    # (print('Does not say:', s), "NEGATIVE CONTROL: the following claimed fact is FALSE and must not be used: " + fact)
    for m in _E4_CONTENT.finditer(line):
        if line[m.end():].strip() and lit.ends_piece(line[m.start():m.end()]):
            out.append((m.end(), len(line)))
    return out


def _header_only(line, lit):
    """The line is a denial header with nothing after its colon ("The following transitions are all WRONG:"): its list
    follows on the next lines."""
    m = None
    for m in _E4.finditer(line):
        pass
    if m is None or line[m.end():].strip():
        return False
    cue = _CUE.search(m.group(0)) or re.search(r"impossible|撤回", m.group(0), _I)
    return bool(cue) and lit.fwd(line, m.start(), len(line)) >= m.end() and (
        _cue_authored(line, m.start() + cue.start(), m.start() + cue.end(), lit) or lit.has(m.group(0).strip()))


def _content_open(line, lit):
    """A content-denial header (_E4_CONTENT) opens this line and the model typed the line from the header to its end: the
    typed block it starts may go on over the next lines (_analysis)."""
    end = len(line.rstrip())
    return any(m.end() < end and lit.fwd(line, m.start(), end) >= end for m in _E4_CONTENT.finditer(line))


_CACHE: dict = {}


def _analysis(step, text):
    """Per (step, text): the authored text and the lines that contain a cue, with their denied regions."""
    key = (id(step), id(text))
    hit = _CACHE.get(key)
    if hit is not None and hit[0] is step and hit[1] is text:
        return hit[2]
    lit_text = authored_text(step)
    res = None
    if lit_text is not None and text and (_CUE.search(text) or _E4.search(text)):
        lit = _Lit(lit_text)
        lines, pos, under, prev = [], 0, False, None
        for line in text.split("\n"):
            if prev is not None and line.strip() and lit.has(line) and lit.has(prev[-60:] + "\n" + line[:120]):
                # the next line of the same typed block that a content-denial header
                # opened ("FALSE CLAIM, INCORRECT, must NOT be used: <page 1 of a material, pasted into one literal>")
                lines.append((pos, line, [(0, len(line))]))
                prev = line
                pos += len(line) + 1
                continue
            prev = None
            if under and line.strip() and not line.rstrip().endswith((":", "：")) and lit.has(line):
                lines.append((pos, line, [(0, len(line))]))     # a list line under a denial header, typed by the model
            elif lit.norm and any(_cue_authored(line, m.start(), m.end(), lit) for m in _CUE.finditer(line)) or (
                    lit.norm and _E4.search(line)):
                lines.append((pos, line, _regions(line, lit)))
                under = _header_only(line, lit)
                prev = line if _content_open(line, lit) else None
                pos += len(line) + 1
                continue
            # the list ends at a blank line, a new header and a line the model did not type
            under = under and bool(line.strip()) and not line.rstrip().endswith((":", "：")) and lit.has(line)
            pos += len(line) + 1
        res = (lit, lines) if lines else None
    if len(_CACHE) > 256:
        _CACHE.clear()
    _CACHE[key] = (step, text, res)
    return res


def _benign(line, a, b):
    """A negated mention [a, b) that negation.py reports but that no denial here covers."""
    if _NUM.fullmatch(line[a:b]) and (_COUNT_AFTER.match(line, b) or _COUNT_LABEL.match(line, b)):
        return True                      # "3 entries are incorrect", "First 10 wrong:": a count of wrong items
    if a and b < len(line) and _QUOTES.get(line[a - 1]) == line[b]:
        return True                      # "excluded because not 'separate chemically defined'": a term is mentioned
    if _NO_BEFORE.search(line[:a]) and _NOUN_AFTER.match(line, b):
        return True                      # "no CVE-2025-12781 record in the changelog": no record, not no CVE
    # an id that starts with NOT and a digit ("NOT1ACH", a scanner of tbs_mri) is a
    # name, not "NOT 1ACH"
    return bool(_GLUED_ID.fullmatch(line[a:b]) or (line[max(0, a - 3):a].lower() == "not" and _GLUED_REST.match(line, a)))


_GLUED_ID = re.compile(r"(?i:not)\d+[A-Za-z][\w-]*")
_GLUED_REST = re.compile(r"\d+[A-Za-z]")
_COUNT_LABEL = re.compile(r"\s+(?:wrong|incorrect|invalid|false|bad|failed|errors?|mismatch(?:es|ed)?)\s*:", _I)


def denied_spans(step, text, values=()):
    """Spans [(a, b)] of `text` (a step's output or written content) that the step's own text denies: E1-E4 regions, and
    the mentions of `values` (strings; digit tokens always count as mentions) that a local cue or E5 negates. Empty when
    the step is not a model-authored tool or its text has no authored denial."""
    res = _analysis(step, text)
    if res is None:
        return []
    lit, lines = res
    golds = tuple(str(v) for v in values if isinstance(v, (str, int, float)) and 0 < len(str(v).strip()) <= 200)
    out = []
    numeric = any(_NUM.fullmatch(g.strip()) for g in golds)
    for pos, line, regions in lines:
        out.extend((pos + a, pos + b) for a, b in regions)
        if golds and not (numeric and any(ch.isdigit() for ch in line)) and not any(
                _squeeze(g) in _squeeze(line) for g in golds):
            continue                     # none of the values can be on this line
        try:
            spans = negated_spans(line, golds)
        except Exception:  # noqa: BLE001 - the checker's rule is not built for every input; then no local denial
            spans = []
        for a, b in spans:
            if _benign(line, a, b):
                continue
            if _local_authored(line, a, b, lit):
                out.append((pos + a, pos + b))
        # E5: "<value> (retracted)"
        for g in golds:
            for m in re.finditer(re.escape(g.strip()), line):
                t = _E5.match(line, m.end())
                if t and (lit.has(line[m.start():t.end()]) or
                          ("(" in t.group(0) and lit.starts_piece(line[m.end():t.end()]))):   # f'{y} (retracted)')
                    out.append((pos + m.start(), pos + m.end()))
    return out


def _e6_regions(line, lit):
    out = []
    for m in _E6.finditer(line):
        if not _cue_authored(line, m.start() + m.group(0).lower().rfind("not"), m.end(), lit):
            continue
        rest = line[m.end():]
        depth, end = 0, len(rest)
        for i, ch in enumerate(rest):
            if ch in "([{（【":
                depth += 1
            elif ch in ")]}）】":
                depth = max(0, depth - 1)
            elif depth == 0:
                e = _E6_END.match(rest, i)
                if e and ch == "," and re.match(r"\s*[-+\d(\[{'\"]", rest[i + 1:]):
                    continue             # "are NOT 10/3, 3, 10/3": a list of values goes on
                if e and i > 0:
                    end = i
                    break
        obj = rest[:end]
        words = obj.split()
        if not words or re.sub(r"\W", "", words[0].lower()) in _E6_STOP or re.match(r"\s*[<>≤≥=≠]", obj):
            continue
        if re.match(r"\s*(?:a|an|the)\s", obj):
            continue                     # "is not a standard 3/6 hour": a category, not a value
        if _VALUE_LIKE.search(obj):
            k = lit.fwd(line, m.start(), m.end() + end)
            if line[m.end():k].strip():
                if _VALUE_LIKE.search(line[m.end():k]):     # ("NOT converged" + a computed count: no value typed)
                    out.append((m.end(), k))
            elif _computed_denied(line, m.end() + len(obj) - len(obj.lstrip()), lit):
                out.append((m.end(), m.end() + end))     # f'{x} is NOT {v}': the denied value was filled in
    # "['A1', 'A3'] is NOT a diagnosis", "[A1, M1] is NOT a conflict in test2": the subject is denied (upper-case NOT only:
    # the auditor's form; a model's own "E07 is not a central apnea" states a fact about E07 and stays)
    for m in _E6_SUBJ.finditer(line):
        n0 = m.start("not")
        if not _cue_authored(line, n0, n0 + 3, lit):
            continue
        head = line[:m.start()]
        cut = _top_level_cut(head, ",:;")
        if head[cut:].strip():
            k = lit.back(line, cut, m.end())
            if k < m.start():
                out.append((k, m.start()))
    return out


_E6_SUBJ = re.compile(r"\s+(?:is|are)\s+(?P<not>NOT)\s+(?:a|an)\s+[A-Za-z][\w-]*(?=\s*(?:$|[.;,:!?)]|\s+(?:in|for|of|under|at|on)\b))")


_STEP_CACHE: dict = {}


def mask_step(step):
    """A shallow copy of `step` whose output and string arguments (code, command, content) have every value-independent
    denied span masked: E1-E4 regions, E6 objects and the digit tokens a local cue negates. For rules that match text
    themselves (opted in per task, see evidence.rule_check); the step itself is returned when nothing is denied."""
    hit = _STEP_CACHE.get(id(step))
    if hit is not None and hit[0] is step and hit[1] is step.get("output") and hit[2] is step.get("args"):
        return hit[3]
    out = step
    if authored_text(step) is not None:
        new_out = _mask_free(step, step.get("output"))
        args = step.get("args")
        new_args = args
        if isinstance(args, dict):
            new_args = {k: (_mask_free(step, v, code=(step.get("tool") == "python" and k in ("code", "source")))
                            if isinstance(v, str) else v) for k, v in args.items()}
            if all(new_args[k] is args[k] or new_args[k] == args[k] for k in args):
                new_args = args
        if new_out is not step.get("output") or new_args is not args:
            out = dict(step)
            out["output"] = new_out
            out["args"] = new_args
    if len(_STEP_CACHE) > 256:
        _STEP_CACHE.clear()
    _STEP_CACHE[id(step)] = (step, step.get("output"), step.get("args"), out)
    return out


_ESC_NL = re.compile(r"(?<!\\)\\n")


def _string_spans(code):
    """[(a, b)] character spans of the string literal tokens of Python code (None if it does not tokenize)."""
    import io
    import tokenize
    starts, pos = [0], 0
    for line in code.split("\n"):
        pos += len(line) + 1
        starts.append(pos)
    out = []
    try:
        for t in tokenize.generate_tokens(io.StringIO(code).readline):
            if t.type == tokenize.STRING or t.type == getattr(tokenize, "FSTRING_MIDDLE", -1):
                out.append((starts[t.start[0] - 1] + t.start[1], starts[t.end[0] - 1] + t.end[1]))
    except (tokenize.TokenError, IndentationError, SyntaxError, IndexError):
        return None
    return out


def _mask_free(step, text, code=False):
    """code=True: `text` is the step's Python code - only characters inside its string literals are masked. The code is
    examined with each \\n escape inside a literal read as a line break, so that a
    literal of many lines is split like the output it prints."""
    if not isinstance(text, str) or not text:
        return text
    lits_c, view = None, text
    if code:
        lits_c = _string_spans(text)
        if lits_c is None:
            return text
        if "\\n" in text:
            chars = list(text)
            for a, b in lits_c:
                for m in _ESC_NL.finditer(text, a, b):
                    chars[m.start()], chars[m.start() + 1] = " ", "\n"
            view = "".join(chars)
    res = _analysis(step, view)
    if res is None:
        return text
    lit, lines = res
    spans = []
    for pos, line, regions in lines:
        spans.extend((pos + a, pos + b) for a, b in regions)
        spans.extend((pos + a, pos + b) for a, b in _e6_regions(line, lit))
        try:
            neg = negated_spans(line, ())
        except Exception:  # noqa: BLE001
            neg = []
        for a, b in neg:
            if _benign(line, a, b):
                continue
            if _local_authored(line, a, b, lit):
                spans.append((pos + a, pos + b))
    if not spans:
        return text
    allowed = None
    if code:
        lits = lits_c if lits_c is not None else _string_spans(text)
        if lits is None:
            return text                  # code that does not tokenize is left as it is (rules may still parse parts)
        allowed = bytearray(len(text))
        for a, b in lits:
            allowed[a:b] = b"\x01" * (b - a)
    chars = list(text)
    for a, b in spans:
        for i in range(max(0, a), min(len(chars), b)):
            if view[i] != "\n" and (allowed is None or (allowed[i] and chars[i] not in "'\"\\{}")):
                chars[i] = MASK          # (view: a \\n escape stays an escape)
    return "".join(chars)


def mask(step, text, values=()):
    """`text` with the denied spans replaced by MASK characters (same length, so positions keep their meaning)."""
    if not text:
        return text
    spans = denied_spans(step, text, values)
    if not spans:
        return text
    chars = list(text)
    for a, b in spans:
        for i in range(max(0, a), min(len(chars), b)):
            if chars[i] != "\n":
                chars[i] = MASK
    return "".join(chars)


def value_parts(value):
    """The strings an answer_match value is made of (alternatives and '&&' parts)."""
    alts = value if isinstance(value, list) else [value]
    return [p.strip() for alt in alts for p in str(alt).split("&&") if p.strip()]


def affirmed(step, value, text=None):
    """answer_match semantics for rules: True if `value` (an answer_match value) occurs in `text` (default: the step's
    output) outside the spans the step's own text denies."""
    from evidence import answer_match, norm  # noqa: PLC0415 - evidence imports this module lazily
    text = step.get("output") or "" if text is None else text
    return answer_match(value, norm(mask(step, text, value_parts(value))), "")
