"""Values that an answer itself negates ("NOT 8471.30", "R2 (not R3)" -> R3, "不是 NOAA 13363", "(8,60) is false").

Used by runner/evaluate/checker.py (REJECT_NEGATED checkers: negated value mentions are removed from the submitted answer
before grading) and runner/evaluate/compare.py (_num: a number that a cue right in front of it negates is not read).

The rule is narrow and local. A broad rule rejects correct answers ("R2 (not R3)", "5.2 seconds, not milliseconds",
"...; no ambiguity remains"), misses other denials ("不是 NOAA 13363", "X is incorrect", "cannot be X"), removes a value
behind an unrelated negation ("a pause with no QRS for 5.2 seconds", "Without rounding: 5.20 s", "非常接近 5.2 秒") and
turns hedges into answers ("13363 (cannot rule out 13364)"). Hence:

- prefix: a cue directly in front of the value; between them only filler words (be-verbs, articles, "the answer", "true
  that", ...), all-caps labels ("NOAA"), opening brackets / quotes, or Chinese 是 / 为 / 区域 / 编号 / 值 / 答案 / 结果;
  "It is not true that the answer is 8471.30", "cannot be 5.2", "不是 NOAA 13363", "错误区域为 NOAA 13363", "R2 (not R3)";
- postfix: a denial right after the value, optionally after one unit word and a be-verb: "5.2 seconds is incorrect",
  "(8, 60) is false", "5 (not correct)", "X doesn't match", "13363 是错误的";
- a list of values ("NOT 50, 58, 114", "{8,3,2} is incorrect") is negated as a whole;
- idioms are inert: double negatives ("cannot rule out", "not excluded", "not impossible"), "no doubt", "not only",
  "no more than", 毫无疑问, 非常, 不超过, ...; numbering ("No 15", "No. 15") is not a cue; a gold value that contains a cue
  ("not covered") is a value, not a cue.

A colon after a non-cue word stays inert ("Without rounding: 5.20 s");
- parenthetical withdrawals right after the value: "心房颤动（不是此诊断）", "化用过度（此结论错误，实际应为不构成）",
  "R2 (this is wrong)", "R2（not correct）"; a parenthesis that names another value keeps its own scope ("R2（不是R3）",
  "R2（R3是错误的）": R3 only);
- dict keys are screened like values ({"NOT A1": ...} -> {"NOT ": ...}) by strip_negated_answer;
- linear time: the context read in front of / after a value is at most _WINDOW characters, so
  a long answer is screened in linear time. runner/evaluate/checker.py applies the screening to every checker that
  does not opt out (REJECT_NEGATED = False). "化用过度（举报不成立）",
  "心房颤动（原报告有误）", "350（原罚款无效）", "R2 (that report is wrong)" comment on something else;
- a label colon denies only with the cue at the start of its clause ("wrong: R2", "...; 错误：R2"); "Price wrong: X",
  "价签错误：X", "错误的是：S2" (the wrong one is S2) name the value;
- a "not a / an / the ...:" or 不是 ...： label denies only when it denies the answer field's own notion (a field-name
  word: "not a rain day:" under rain_days) or a notion the same text also affirms ("雨天：...；不是雨天：..."); "Not a
  trading day: 2002-07-04" under holidays describes the date; never in error / exclusion lists;
- a predicate field's denial covers only the values next to it ("R3 is not covered", "not covered (R2)", "non-obstructive:
  E03"), not its whole clause ("R2. R3 is not covered" keeps R2);
- gold metadata (wrong_paths, notes) that is a bare denial word ("wrong") does not mask that word as a value;
- lists of items with a problem ("overcharged_upcs", "inconsistent_cases", "underpaid", ...) are error lists, where only
  a cue in front ("NOT R02") or an explicit withdrawal of the item ("R02（不是此答案）", "R02 (not this answer)") counts.
"""
import bisect
import functools
import re

_I = re.I
# words that may stand between a prefix cue and the value it negates
_FILLER = {
    'be', 'is', 'are', 'was', 'were', 'been', 'being', 'the', 'a', 'an', 'this', 'that', 'it', 'its', "it's", 'exactly',
    'simply', 'just', 'actually', 'really', 'equal', 'equals', 'to', 'true', 'correct', 'right', 'case', 'answer', 'value',
    'result', 'number', 'code', 'region', 'solution', 'final', 'either', 'one'}
_CJK_FILLER = re.compile(r"(?:是|为|等于|区域|编号|值|答案|结果|就|正确的|正确|的)$")
_PREFIX_WORDS = (r"not|never|cannot|can\s+not|neither|nor|except|excluding|other\s+than|instead\s+of|rather\s+than|anything\s+but"
                 r"|no")
_PREFIX_CJK = r"≠|!=|=/=|不是|并非|并不是|不为|不等于|而非|非|不|没有|无|未|排除|除了"


@functools.lru_cache(maxsize=None)
def _prefix_cue(count=False):
    """count=True: error counts ("错误15个", "incorrect: 15") - "wrong" / "incorrect" / 错误 / 错 label the count there."""
    words = _PREFIX_WORDS + ("" if count else r"|wrong|incorrect")
    cjk = _PREFIX_CJK + ("" if count else r"|错误|错")
    return re.compile(r"(?:\b(?:" + words + r")|\b\w+n't|" + cjk + r")$", _I)


_UNIT = r"(?:\s*(?:[%°]?[A-Za-z]+\b|[%°]|[秒分钟小时天个次度年月日号]+))?"      # "seconds", "%", "°C", "秒"
_BE = r"\s*(?:is|are|was|were|seems|appears|would\s+be)"
_BE_ONE = r"\s*(?:is|was|seems|appears|would\s+be)"   # count=True: "15 were incorrect" counts 15 incorrect items
_ROLE = (r"(?:(?:correct|right|true|final|actual|real)\s+)?(?:answer|solution|value|result|level|class|region|number|code|one"
         r"|choice|option|case|figure|count|total|interval|reading)")
# what a parenthetical withdrawal may name as its subject - the value itself, by a
# demonstrative (此结论 / 这个答案 / 该值 / this answer / that figure)
_CJK_REF = (r"(?:此|这|该|上述|以上|本)\s*(?:个|项|一项)?\s*(?:结论|答案|诊断|判断|判定|结果|数值|数据|值|数字|选项|认定|定性|说法"
            r"|分类|等级|级别|区域|编号|日期|金额|评级|意见|回答)?")
_EN_REF = r"(?:answer|value|result|figure|number|level|region|code|one|entry|item|choice|option|guess|estimate|reading|date)"


@functools.lru_cache(maxsize=None)
def _postfix(count=False, exclusion=True):
    """A denial right after a value. count=True: error counts (only a denial of the number itself: "15 is incorrect";
    "15 incorrect prices", "Prices: 15 incorrect", "15 prices are incorrect", "15 were incorrect" state a count).
    exclusion=False: "excluded" / "rejected" / "ruled out" / 排除 name an outcome, not a denial (eligibility screening:
    "4.2.5 (excluded)" = excluded by criterion 4.2.5)."""
    unit = "" if count else _UNIT
    be = _BE_ONE if count else _BE
    deny = (r"(?:incorrect|inaccurate|erroneous|mistaken|false|wrong|invalid|an?\s+(?:mistake|misreading|error|typo)"
            r"|too\s+(?:high|low|large|small)" + (r"|excluded|rejected|ruled\s+out" if exclusion else "") + r")\b")
    paren = r"not(?:\s+(?:correct|right|valid|it))?|incorrect|wrong|false|invalid" + (r"|rejected|excluded" if exclusion else "")
    cjk = r"是错误的|是错的|错误|不对|不正确|不成立|不是正确|不可能" + (r"|被排除|已排除" if exclusion else "")
    if count:
        cjk = r"是错误的|是错的|不对|不正确|不成立"
    alts = [
        # "5.2 seconds is not correct", "R2 isn't right", "5 not valid", "5.2 s is not accurate"
        r"^" + unit + r"(?:" + be + r")?(?:\s+not|n't)\s+(?:correct|right|valid|true|accurate)\b",
        # "R2 is not the answer", "R2 is not the level.", "13363 is not the correct region." (a role, then the end of the
        # clause; "13363 is not the nearest region" / "5.2 s is not an artifact" describe the value instead)
        r"^" + unit + be + r"(?:\s+not|n't)\s+(?:the|a|an)\s+" + _ROLE + r"(?=\s*(?:[.,;:!?)\]]|$))",
        # "4 is incorrect", "(8, 60) is false", "5.2 s was a misreading"
        r"^" + unit + be + r"\s*" + deny,
        r"^" + unit + r"(?:" + be + r")?\s*(?:does(?:n't|\s+not)\s+match|cannot\s+be\s+(?:right|correct|it|the\s+\w+))\b",
        r"^" + unit + r"\s*[(（]\s*(?:" + paren + r")\s*[)）]",
        r"^" + unit + r"\s*(?:是|为|这个|该值)?\s*(?:" + cjk + r")",
        r"^" + unit + r"\s*[(（]\s*(?:" + _CJK_REF + r"\s*(?:是|为)?\s*)?(?:错误|错的|有误|不对|不正确|不成立|无效)"
        r"(?=\s*的?\s*(?:[）)，,。.;；、!！]|$))",
        # "（不是此书号）", "（并非这个编号）": not this <anything> (but "（不是这样算的）" is about the method)
        r"^" + unit + r"\s*[(（]\s*(?:不是|并非)\s*(?:(?:此|这|该|上述|以上|本)(?![样么里些])\s*(?:(?![不非无没未])[\u4e00-\u9fff]){0,4})?"
        r"(?=\s*(?:[）)，,。.;；、!！]|$))",
        r"^" + unit + r"\s*[(（]\s*(?:this|that|it)(?:\s+" + _EN_REF + r")?\s+(?:is|was)\s+(?:not\s+(?:correct|right|valid|true)"
        r"|incorrect|wrong|false|invalid|an?\s+(?:mistake|error))(?=\s*(?:[)）,;.]|$))",
    ]
    if not count:
        # bare "R3 wrong", "5 incorrect": the adjective must not go on to modify a noun ("15 incorrect prices")
        alts.append(r"^" + unit + r"\s*" + deny + r"(?!\s+[A-Za-z\u4e00-\u9fff])")
    return re.compile("|".join(alts), _I)


@functools.lru_cache(maxsize=None)
def _withdrawal():
    """an explicit withdrawal of the value itself right after it, read in error /
    problem lists too (where a postfix otherwise describes the item: "R02 (wrong)", "R02（价签错误）"): "R02（不是此答案）",
    "D01（并非该项）", "R02 (not this answer)", "R02 (this is not the answer)"."""
    return re.compile(r"^" + _UNIT + r"\s*[(（]\s*(?:(?:不是|并非)\s*(?:此|这|该|上述|以上|本)(?![样么里些])\s*(?:(?![不非无没未])"
                      r"[\u4e00-\u9fff]){0,4}|(?:(?:this|it)\s+is\s+)?not\s+(?:this|the)\s+(?:answer|one|item|value|entry))"
                      r"(?=\s*(?:[）)，,。.;；、!！]|$))", _I)


# idioms that contain a cue word but deny nothing about a value (replaced by blanks before the cues are looked for)
_IDIOM = re.compile(
    r"\b(?:cannot|can't|can\s+not)\s+(?:rule\s+out|exclude|be\s+ruled\s+out|be\s+excluded)|\bnot\s+(?:ruled\s+out|excluded|"
    r"impossible|unlikely|incorrect|inaccurate|wrong|false|invalid|only|more\s+than|less\s+than|later\s+than|earlier\s+than"
    r"|counting)|\bno\s+(?:doubt|ambiguity|longer|other|question|more\s+than|less\s+than|later\s+than|earlier\s+than)"
    r"|\bwithout\s+(?:a\s+)?doubt|\bnothing\s+else"
    r"|毫无疑问|无疑|非常|无论|不仅|不超过|不少于|不低于|不高于|不早于|不晚于|无误|并不难|不排除|没错|不错|没有错|错不了", _I)
# a token starts at the start of its letter run, so a long run of letters without a digit is scanned once
_VALUE_TOKEN = re.compile(r"(?<![A-Za-z])[A-Za-z]*\d[A-Za-z0-9_.\-/:]*(?<![.:/-])")   # ASCII only: "5.2秒是错误的" -> "5.2"
_CUE_GLUED = re.compile(r"(?:NOT|Not|not)(?=\d)")          # "NOT15": the cue is glued to the number
# numbering, not a cue: "No 15", "No. 15", "no. 15" right in front of a number ("no R2", "There is no 5.2-second
# interval", "No NOAA 13363" are denials)
_NUMBERING = re.compile(r"(?:\b[Nn]o\.|\bNO\.|\bNo)\s*$")
_SIGN = '+-\u2212\u00b1\uff0d'                               # "+5.2", "-8", "−6.2", "±3"
_LIST_SEP = re.compile(r"^(?:\s*(?:,|/|&|\band\b|\bor\b|、|，|和|或)\s*|\s+)$", _I)   # not ";": "13363; 13362 was ruled out"
_BRIDGE_TOKEN = re.compile(r"([^\s:：]+)\s*$")
# characters of context read in front of / after a value (linear time)
_WINDOW = 256
_OPEN = re.compile(r"[(\[{（\"'“‘「:：]+$")        # opening brackets / quotes, and a label colon ("wrong: R2")
# a clause-initial denial label right in front of the value ("...; not a rain day: 2024-01-02",
# "不是雨天：2024-01-02"); only "not a / an / the" and 不是 / 并非 labels: "No QRS: 5.2 s", "非工作日：..." describe the value.
# only where _label_denies() finds the label denying the field's own notion (en / cjk: the label's noun)
_LABEL = re.compile(r"(?:^|[\n;,.!?(\[{|•*>]|\s[-–—]|[，；。、（])\s*(?:not\s+(?:a|an|the)(?P<en>(?:\s+[A-Za-z][\w'’-]*){1,3})"
                    r"|(?:不是|并非)(?P<cjk>[\u4e00-\u9fff]{1,6}))\s*[:：]\s*[(\[{（\"'“‘「]*$", _I)
# label words that name no notion of their own ("not a valid date:", "not the correct value:")
_GENERIC_WORDS = frozenset(
    'day date item value entry one case thing number record row time valid correct right real true actual proper final '
    'good same new old'.split())
# a label cue ("wrong", "incorrect", 错误, 错) in front of a colon denies only at the
# start of its clause ("wrong: R2", "R1 correct; wrong: R2", "（错误：R2）"); "Price wrong: X", "价签错误：X" name the
# value's problem. Behind the colon only role words may stand ("Incorrect answer: 5"), no 的 / 是 ("错误的是：S2")
_LABEL_CUES = frozenset(('wrong', 'incorrect', '错误', '错'))
_CLAUSE_START = re.compile(r"(?:^|[\n;,.!?(\[{|•*>\"'“‘「（，；。、：:]|\s[-–—])\s*(?:the\s+)?$", _I)
_ROLE_WORDS = frozenset(('answer', 'value', 'result', 'number', 'region', 'level', 'code', 'solution', 'one', 'option',
                         'choice', 'reading', 'figure'))


def _stem(w):
    w = w.lower().strip("'’-")
    if len(w) > 4 and w.endswith('ies'):
        return w[:-3] + 'y'
    if len(w) > 3 and w.endswith('s') and not w.endswith('ss'):
        return w[:-1]
    return w


def _label_denies(m, s, field):
    """a "not a <noun>:" / 不是<noun>： label (a _LABEL match m) denies the value
    behind it when the noun is the answer field's own notion (a non-generic word of the field name: "not a rain day:"
    under rain_days) or the same text s also affirms the noun ("Rain days: ...; not a rain day: ...", "雨天：...；不是雨天：
    ..."). "Not a trading day: 2002-07-04" under holidays, "不是工作日：2024-07-04" describe the value."""
    if m.group('en'):
        words = re.findall(r"[A-Za-z][\w'’-]*", m.group('en'))
        own = {_stem(w) for w in words} - _GENERIC_WORDS
        if field and own & {_stem(w) for w in re.split(r"[^A-Za-z]+", str(field)) if len(w) > 2}:
            return True
        pat = r"(?<![A-Za-z])" + r"\s+".join(re.escape(w) for w in words) + r"(?:s|es)?(?![A-Za-z])"
        before = re.compile(r"\bnot\s+(?:a|an|the)\s*$", _I)
    else:
        pat = re.escape(m.group('cjk'))
        before = re.compile(r"(?:不是|并非|非|不)\s*$")
    return any(not before.search(s[max(0, x.start() - 12):x.start()]) for x in re.finditer(pat, s, _I))


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from _strings(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _strings(v)


def _value_spans(s, gold_strings):
    """Spans of the value mentions in s: occurrences of gold string values (word-bounded, case-insensitive; longest
    first) and tokens that contain a digit."""
    spans = []
    taken = bytearray(len(s))             # characters already inside a span ( linear overlap test)

    def add(a, b):
        if taken.find(1, a, b) < 0:
            spans.append((a, b))
            taken[a:b] = b'\x01' * (b - a)
    for g in sorted(gold_strings, key=len, reverse=True):
        g = g.strip()
        if not g:
            continue
        for m in re.finditer(r"(?<![A-Za-z0-9_])" + re.escape(g) + r"(?![A-Za-z0-9_])", s, _I):
            add(m.start(), m.end())
    for m in _VALUE_TOKEN.finditer(s):
        add(m.start(), m.end())
    # a sign in front of a value belongs to it ("not +5.2 seconds", "not {+8,+3}", "Not (-8,-60)"), unless it joins two
    # words ("COVID-19")
    out = []
    for a, b in sorted(spans):
        if a and s[a - 1] in _SIGN and (a == 1 or not s[a - 2].isalnum()) and not (out and out[-1][1] > a - 1):
            a -= 1
        out.append((a, b))
    return out


def _word(c):
    return c.isalnum() or c == '_'


def _head(masked, a):
    """The text in front of position a, at most _WINDOW characters. A cut window starts with a line break, which ends
    the context like a real one, and an 'x' when the cut splits a word ("knot" must not become the cue "not")."""
    lo = a - _WINDOW
    if lo <= 0:
        return masked[:a]
    return ('\nx' if _word(masked[lo - 1]) and _word(masked[lo]) else '\n') + masked[lo:a]


def _prefix_negated(masked, a, digit=False, count=False, label=None):
    """True if a cue stands directly in front of position a, with only filler between. digit: the value starts with a
    digit (only then can "No" / "No." right in front of it be numbering). label: called with a _LABEL match in front of
    the value, True if that label denies it."""
    head = _head(masked, a)
    if label is not None and not count:
        m = _LABEL.search(head.rstrip())
        if m and label(m):
            return True                   # "...; not a rain day: 2024-01-02" under rain_days
    colon = False
    for step in range(8):
        if '\n' in head[len(head.rstrip()):]:
            return False                  # a line break (a table cell, a list line) ends the context: "Resolved?  NO\n15"
        head = head.rstrip()
        bare = _OPEN.sub('', head)
        colon = colon or ':' in head[len(bare):] or '：' in head[len(bare):]
        head = bare.rstrip()
        m = _prefix_cue(count).search(head)
        if m:
            if colon:
                cue = m.group().lower()
                if cue == 'no':
                    return False          # "Invoice no: 51109338", "No: 15" (a number label or a yes/no cell)
                if cue in _LABEL_CUES and not _CLAUSE_START.search(head[:m.start()]):
                    return False          # "Price wrong: 482160931729", "价签错误：X"
            return not (step == 0 and digit and _NUMBERING.search(head))
        if colon:
            # behind a label colon only role words ("Incorrect answer: 5"); "错误的是：S2", "错误项：S2",
            # "The incorrect statement is: C3" name the value
            m = _BRIDGE_TOKEN.search(head)
            if m and m.group(1).lower() in _ROLE_WORDS:
                head = head[:m.start()]
                continue
            return False
        m = _CJK_FILLER.search(head)
        if m:
            head = head[:m.start()]
            continue
        m = _BRIDGE_TOKEN.search(head)
        if not m:
            return False
        tok = m.group(1)
        if tok.lower().strip('"\'') in _FILLER or re.fullmatch(r"[A-Z]{2,6}", tok):
            head = head[:m.start()]
            continue
        return False
    return False


def _tail(masked, b):
    """The text after position b, at most _WINDOW characters. A cut window ends with 'x' (the cut splits a word) or a NUL,
    neither of which a postfix pattern reads as an end of clause."""
    hi = b + _WINDOW
    if hi >= len(masked):
        return masked[b:]
    return masked[b:hi] + ('x' if _word(masked[hi]) else '\x00')


_CLOSE = re.compile(r"\s*[)\]}）]")


# an exclusion of the values from a negative statement is a double negative that
# affirms them: "All except A, D, E are unsolvable", "Every value other than 13363 is incorrect", "None (of them) except
# A, D, E can be solved". The exclusion cue directly in front of the list (only filler words / brackets between) ...
_EXCL_NOUN = (r"(?:boards?|configurations?|positions?|options?|values?|answers?|items?|ones?|regions?|codes?|numbers?"
              r"|cases?|entries|entry)")
_EXCL_CUE = re.compile(r"\b(?:except|excluding|other\s+than)(?:\s+(?:the|a|an|" + _EXCL_NOUN + r"|(?-i:[A-Z]{2,6})))*"
                       r"[\s(\[{（\"'“‘]*$", _I)
# ... and either a negative quantifier right in front of the cue ("None except", "None of them except", "No board except")
_NONE_BEFORE = re.compile(r"(?:^|(?<=[\s,;:(\[\"'“‘]))(?:none|nothing|nobody|no\s+one|no(?:\s+other)?\s+" + _EXCL_NOUN + r")"
                          r"(?:\s+of\s+(?:them|these|those|the\s+\w+))?\s*,?\s*$", _I)
# ... or a negative predicate right after the list, in its clause ("... are unsolvable", "... is incorrect", "... are not
# solvable", "... cannot be solved", "Except A, D, E, all are unsolvable"); idioms such as "not wrong" are already blanked
# in the masked text
_NEG_PRED_AFTER = re.compile(r"^[\s)\]}）\"'”’]*(?:,\s*(?:all(?:\s+(?:the\s+)?others)?|everything(?:\s+else)?|the\s+(?:rest|others)"
                             r"|others)\s+)?(?:(?:other\s+)?" + _EXCL_NOUN + r"\s+)?"
                             r"(?:(?:are|is|were|was|remains?|seems?|appears?|would\s+be|will\s+be)\s+"
                             r"(?:all\s+|both\s+|also\s+|still\s+)?)?(?:not\b|never\b|un[a-z]*able\b|insoluble\b|infeasible\b"
                             r"|impossible\b|wrong\b|incorrect\b|false\b|invalid\b|erroneous\b|cannot\b|can't\b|can\s+not\b"
                             r"|isn't\b|aren't\b|has\s+no\b|have\s+no\b)", _I)


def _exclusion_affirms(masked, a, b):
    """True if the values in masked[a:b] (a list) are excluded from a negative statement."""
    head = _head(masked, a)
    m = _EXCL_CUE.search(head)
    if not m:
        return False
    return bool(_NONE_BEFORE.search(head[:m.start()]) or _NEG_PRED_AFTER.match(_tail(masked, b)))


def negated_spans(s, gold_strings=(), postfix=True, count=False, exclusion=True, field=None, labels=True,
                  withdrawals=False, double_negatives=False):
    """Spans of the value mentions that s itself negates (see the module docstring). postfix=False: prefix cues only;
    count=True: the values are error counts; exclusion=False: "excluded" / "rejected" are outcomes (see _postfix).
    field: the answer field s belongs to (top-level name; None: unknown); labels=False: "not a ...:" labels are not read
    (error / exclusion lists); see _label_denies. withdrawals=True with postfix=False: the explicit
    withdrawals of _withdrawal() are still read (error / problem lists). double_negatives=True (set by
    strip_negated_answer only): values excluded from a negative statement are affirmed, not negated (_exclusion_affirms)."""
    spans = _value_spans(s, gold_strings)
    masked = list(s)
    for a, b in spans:                    # cue words inside value mentions (gold strings such as "not covered") are inert
        masked[a:b] = '\x00' * (b - a)
    masked = ''.join(masked)
    masked = _IDIOM.sub(lambda m: ' ' * len(m.group()), masked)
    seen = {}                             # per label noun: _label_denies reads all of s (linear time)

    def label(m):
        key = (m.group('en'), m.group('cjk'))
        if key not in seen:
            seen[key] = _label_denies(m, s, field)
        return seen[key]
    label = label if labels else None
    neg = [bool(_CUE_GLUED.match(s, a)) or _prefix_negated(masked, a, s[a:a + 2].lstrip(_SIGN)[:1].isdigit(), count, label)
           for a, _b in spans]
    post = [None] * len(spans)
    if postfix:
        for i, (a, b) in enumerate(spans):
            m = _postfix(count, exclusion).search(_tail(masked, b).lstrip(')]}）"\'”’'))
            if m and (b == len(s) or masked[b:b + 1] != '-'):
                post[i] = m
    elif withdrawals:
        for i, (a, b) in enumerate(spans):
            m = _withdrawal().search(_tail(masked, b).lstrip(')]}）"\'”’'))
            if m:
                post[i] = m
    # lists: a negation in front of the first member covers the whole list ("NOT 50, 58, 114", "not {8, 3, 2}"); a denial
    # after the last member covers it when the list is bracketed or the verb is plural ("{8,3,2} is incorrect", "R2, R3
    # are wrong"); otherwise only that member ("13363, 13362 is wrong", "13363，13362是错误的": 13362 only)
    groups, cur = [], [0] if spans else []
    for i in range(1, len(spans)):
        between = s[spans[i - 1][1]:spans[i][0]]
        if _LIST_SEP.match(between):
            cur.append(i)
        else:
            groups.append(cur)
            cur = [i]
    if cur:
        groups.append(cur)
    if double_negatives:   # See _exclusion_affirms
        for g in groups:
            if neg[g[0]] and _exclusion_affirms(masked, spans[g[0]][0], spans[g[-1]][1]):
                neg[g[0]] = False
                if post[g[-1]] is not None and _NEG_PRED_AFTER.match(_tail(masked, spans[g[-1]][1])):
                    post[g[-1]] = None    # "All values except 13363 are incorrect": the denial is of the others
    for g in groups:
        first, last = spans[g[0]][0], spans[g[-1]][1]
        k = first
        while k > 0 and s[k - 1].isspace():
            k -= 1
        bracketed = k > 0 and s[k - 1] in '([{（' and _CLOSE.match(s, last)
        whole = len(g) > 1 and (neg[g[0]] or (post[g[-1]] is not None and (bracketed or re.search(r"\b(?:are|were)\b", post[g[-1]].group(), _I))))
        for i in g:
            neg[i] = neg[i] or whole or post[i] is not None
    return [sp for sp, n in zip(spans, neg) if n]


def _cut(s, spans):
    parts, pos = [], 0
    for a, b in sorted(set(spans)):
        if a < pos:
            continue
        parts.append(s[pos:a])
        pos = b
    return ''.join(parts) + s[pos:] if parts else s


def strip_negated(s, gold_strings=(), postfix=True, count=False, exclusion=True, field=None, labels=True):
    """s with the negated value mentions removed ("R2 (not R3)" -> "R2 (not )", "NOT 8471.30" -> "NOT ")."""
    return _cut(s, negated_spans(s, gold_strings, postfix, count, exclusion, field, labels))


# one-word answer fields that name a predicate. Adjectives in -ed / -ible / -able
# ("covered", "affected", "eligible") and a few others; not nouns in -al / -ant / -ent / -ive ("total", "interval")
_PREDICATE_FIELD = re.compile(r"[a-z]{3,}(?:ed|ible|able)|safe|mute|paid|underpaid|central|obstructive|compliant|noncompliant"
                              r"|valid|active|present|relevant|significant|consistent|legal")
# between the values and a denial of the predicate after them: "R3 is not covered", "Nepal not eligible", "R2 (not
# covered)", "R2: not covered", "R2, R3 are not covered"
_PRED_BEFORE = re.compile(r"\s*(?P<open>[(（]\s*)?(?:[:：\-–—]\s*)?(?:(?P<verb>is|are|was|were|be)\s+(?:(?:still|also|all|both)\s+)?)?",
                          _I)
# between a denial of the predicate and the values after it: "not covered (R2)", "non-obstructive: E03", "Not eligible R2"
_PRED_AFTER = re.compile(r"\s*(?:[(（\[:：\-–—]\s*)?")


@functools.lru_cache(maxsize=None)
def _predicate_denial(field):
    """a one-word answer field that names a predicate ("covered", "eligible", "affected", "safe")
    is denied by "not <field>", "un<field>", "in<field>", "non-<field>": under "covered", "This incident is not covered
    (R2)" withdraws R2; under "eligible", "Not eligible (Nepal)" withdraws Nepal."""
    if not _PREDICATE_FIELD.fullmatch(field):
        return None                       # a noun field ("answer", "codes", "regions", "status", "total") names no predicate
    w = re.escape(field)
    return re.compile(r"\b(?:not|never|no\s+longer|isn't|aren't|wasn't|weren't)\s+(?:be\s+|been\s+)?" + w + r"\b"
                      r"|\b(?:un|in|non-?)" + w + r"\b", _I)


def predicate_denied_spans(s, field, gold_strings=()):
    """Value mentions of s that a denial of the field's own predicate covers (see _predicate_denial). "R2. R3 is not covered" keeps R2, "mute bars 1-5, unmute at 6" keeps 1-5. A gold value that
    contains the phrase ("not covered") is a value, not a denial."""
    pat = _predicate_denial(str(field).lower())
    if pat is None:
        return []
    spans = _value_spans(s, gold_strings)
    if not spans:
        return []
    text = _IDIOM.sub(lambda m: ' ' * len(m.group()), s)
    group = [0]                           # list groups: members joined by _LIST_SEP ("R2, R3", "India and China")
    for i in range(1, len(spans)):
        group.append(group[-1] + (0 if _LIST_SEP.match(s[spans[i - 1][1]:spans[i][0]]) else 1))
    start = {a: i for i, (a, _b) in enumerate(spans)}
    starts = [a for a, _b in spans]
    ends = [b for _a, b in spans]          # increasing: the spans do not overlap
    out = set()
    for m in pat.finditer(text):
        k = bisect.bisect_right(starts, m.start()) - 1
        if k >= 0 and m.end() <= spans[k][1]:
            continue                      # the phrase is (inside) one value: a gold value "not covered"
        j = start.get(_PRED_AFTER.match(text, m.end()).end())
        if j is not None:                 # the list right after the denial
            out.update(k for k in range(j, len(spans)) if group[k] == group[j])
        i = bisect.bisect_right(ends, m.start()) - 1     # the last value that ends before the denial
        if i < 0:
            continue
        before = _PRED_BEFORE.fullmatch(s, spans[i][1], m.start())
        if before is None or (before.group('open') and not _CLOSE.match(text, m.end())):
            continue                      # "1250 (not total of line items)": the parenthesis goes on
        if (before.group('verb') or '').lower() in ('are', 'were'):
            out.update(k for k in range(i + 1) if group[k] == group[i])
        else:
            out.add(i)
    return [spans[k] for k in sorted(out)]


# a bare denial word is a value only where the gold answer's fields hold it; in the
# metadata of gold/answer.json (wrong_paths "result": "wrong", notes) it would mask the cue ("nhm (wrong)" kept nhm)
_DENIAL_WORD = re.compile(r"\s*(?:wrong|incorrect|false|invalid|untrue|erroneous|错误|错|不对|不正确|有误|无效)\s*[.!。！]?\s*", _I)


def _gold_strings(gold):
    fields = gold.get('fields') if isinstance(gold, dict) else None
    own = set(_strings(fields)) if isinstance(fields, dict) else None
    return {g for g in _strings(gold) if isinstance(g, str) and 0 < len(g.strip()) <= 80
            and not (own is not None and g not in own and _DENIAL_WORD.fullmatch(g))}


# answer fields that list wrong / unmatched / flagged ... items ("wrong_sentences", "unmatched_txn",
# "flagged_merchants") or rejected / excluded items ("rejected_claims", "peak_holidays_excluded"). An item there is
# described, not withdrawn, by the word that names the list: in an error list "S2 is incorrect", "S2 (wrong)", "wrong: S2"
# name S2 (only a cue in front withdraws it: "NOT S2", "不是 S2"; prefix cues of the count mode, no postfix); in an
# exclusion list "AY-0905 (rejected)", "2002-07-04 (excluded)" name the item (exclusion=False; "is incorrect" still denies).
# lists of items with a problem are error lists too ("overcharged_upcs": ["Price wrong: 482160931729"],
# "inconsistent_cases": ["Incorrect: R02"], "underpaid", "needs_change", "out_of_window", "reduced_claims", ...); an
# explicit withdrawal of the item itself still counts there ("R02（不是此答案）", "R02 (not this answer)": _withdrawal).
ERROR_LIST_FIELD = re.compile(
    r"(?:^|_)(?:wrong|incorrect|invalid|erroneous|bad|flagged|unmatched|mismatch(?:es|ed)?|errors?|violations?"
    r"|discrepanc(?:y|ies)|failed|failures?|duplicates?"
    r"|overcharged|undercharged|overpaid|underpaid|inconsistent|inconsistenc(?:y|ies)|noncompliant|non_compliant"
    r"|exceedances?|breach(?:es)?|unbacked|unpriced|reduced|anomal(?:y|ies)|outliers?|issues?|problems?|defects?"
    r"|needs_change|out_of_window)(?:_|$)", _I)
EXCLUSION_LIST_FIELD = re.compile(r"(?:^|_)(?:rejected|excluded|denied|ineligible)(?:_|$)", _I)


def strip_negated_answer(answer, gold, count=False, exclusion=True, described_fields=False):
    """(answer with negated value mentions removed from every string, list of (original, stripped) pairs changed).
    count / exclusion: see _postfix (a checker sets REJECT_NEGATED = {'count': True} or {'exclusion': False}).
    Dict keys below the top level are screened too ( {"rhythm": {"NOT A1": ...}} named A1 before);
    the top-level keys are the answer_schema field names. A "not a ...:" label is read against the top-level field it
    stands in.
    described_fields: the items (a string value, or the strings of a list value) of a top-level field whose name matches
    ERROR_LIST_FIELD / EXCLUSION_LIST_FIELD are read as described there (no "not a ...:" labels either), and the values
    under a one-word predicate field that the answer denies the predicate of are removed (predicate_denied_spans) (round
    6; runner/evaluate/checker.py sets it for REJECT_NEGATED = True and for the default)."""
    golds = _gold_strings(gold)
    changed = []

    def text(v, field, **mode):
        t = v.replace('\u2212', '-').replace('\uff0d', '-')   # "−5.2": minus
        spans = negated_spans(t, golds, field=field, **mode)
        if described_fields and field is not None:
            spans += predicate_denied_spans(t, field, golds)
        new = _cut(t, spans) if spans else t
        if new != v:
            changed.append((v, new))
        return new

    def item(v, field, **mode):
        if isinstance(v, str):
            return text(v, field, labels=False, **mode)
        if isinstance(v, list):
            return [item(x, field, **mode) if isinstance(x, str) else walk(x, field=field) for x in v]
        return walk(v, field=field)

    def screen(k, v):
        if isinstance(k, str) and ERROR_LIST_FIELD.search(k):
            return item(v, k, postfix=False, count=True, withdrawals=True)
        if isinstance(k, str) and EXCLUSION_LIST_FIELD.search(k):
            return item(v, k, count=count, exclusion=False)
        return walk(v, field=k if isinstance(k, str) else None)

    def walk(v, top=False, field=None):
        if isinstance(v, str):
            # double negatives ("All except A, D, E are unsolvable") affirm their
            # values; not in error / exclusion lists (item() above), where "all except S2 are wrong" does not list S2
            return text(v, field, count=count, exclusion=exclusion, double_negatives=True)
        if isinstance(v, dict):
            out = {}
            for k, x in v.items():
                if isinstance(k, str) and not top:
                    nk = strip_negated(k, golds, count=count, exclusion=exclusion, field=field)
                    if nk != k:
                        changed.append((k, nk))
                        k = nk
                out[k] = walk(x, field=(k if top and isinstance(k, str) else field))
            return out
        if isinstance(v, list):
            return [walk(x, field=field) for x in v]
        if isinstance(v, tuple):
            return tuple(walk(x, field=field) for x in v)
        return v
    if described_fields and isinstance(answer, dict):
        return {k: screen(k, x) for k, x in answer.items()}, changed
    return walk(answer, top=True), changed


def negated_value(answer, gold):
    """First submitted string that negates one of its own values (kept for callers of the first version); None if none."""
    golds = _gold_strings(gold)
    for s in _strings(answer):
        if negated_spans(s, golds):
            return s
    return None
