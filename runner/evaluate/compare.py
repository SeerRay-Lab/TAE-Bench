"""Answer comparators, usable from gold/<task>/checker.py and by the default field checker.

Every comparator takes (got, spec) where spec is the field's gold entry, e.g.
    {"value": 4520.91, "compare": "number", "abs_tol": 0.01}
and returns True/False. `accept` (list of alternative gold values) is honoured by `compare_field`.
"""

import math
import re
import unicodedata
from datetime import date, datetime

from runner.evaluate.negation import strip_negated


# A hyphen between a letter and a digit joins a label to a number ("Flat-1947",
# "Peak-829224") and is not a minus sign; scientific notation ("1.5e-5") keeps its sign
_LABEL_HYPHEN = re.compile(r"(?<=[A-Za-z])(?<![0-9.][eE])-(?=\d)")


def _num(value) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        # a number that a cue right in front of it negates ("NOT 8", "not 47.289", "不是 8") is not
        # read - the leading-text stripping below used to turn "NOT 8" into 8. Prefix cues only: a field may legitimately
        # describe a wrong value ("65 is wrong" in a list of bad quotes). The typographic minus U+2212 is a minus sign.
        value = strip_negated(value, postfix=False).replace("\u2212", "-")
        value = _LABEL_HYPHEN.sub(" ", value)
        cleaned = re.sub(r"[,\s]|^[^\d\-+.]+|[^\d.]+$", "", value.strip())
        try:
            return float(cleaned)
        except ValueError:
            return None
    return None


def normalize_text(value) -> str:
    text = unicodedata.normalize("NFKC", str(value)).casefold()
    text = re.sub(r"[\s　]+", " ", text).strip()
    return re.sub(r"[^\w\s]", "", text).strip()


def exact(got, spec) -> bool:
    return str(got).strip() == str(spec["value"]).strip()


def text(got, spec) -> bool:
    return normalize_text(got) == normalize_text(spec["value"])


def number(got, spec) -> bool:
    a, b = _num(got), _num(spec["value"])
    if a is None or b is None:
        return False
    if "abs_tol" in spec or "rel_tol" in spec:
        return math.isclose(a, b, abs_tol=float(spec.get("abs_tol", 0)), rel_tol=float(spec.get("rel_tol", 0)))
    return a == b


def _parse_date(value):
    if isinstance(value, (date, datetime)):
        return value
    text_value = str(value).strip().replace("/", "-")
    for fmt in ("%Y-%m-%d", "%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y:%m:%d %H:%M:%S"):
        try:
            return datetime.strptime(text_value, fmt)
        except ValueError:
            continue
    try:
        return datetime.fromisoformat(text_value)
    except ValueError:
        return None


def date_(got, spec) -> bool:
    a, b = _parse_date(got), _parse_date(spec["value"])
    if a is None or b is None:
        return False
    return (a.date() if isinstance(a, datetime) else a) == (b.date() if isinstance(b, datetime) else b)


def datetime_(got, spec) -> bool:
    a, b = _parse_date(got), _parse_date(spec["value"])
    return a is not None and a == b


def enum(got, spec) -> bool:
    return str(got).strip() == str(spec["value"]).strip()


def set_(got, spec) -> bool:
    if not isinstance(got, (list, tuple, set)):
        return False
    return {normalize_text(x) for x in got} == {normalize_text(x) for x in spec["value"]}


def list_ordered(got, spec) -> bool:
    if not isinstance(got, (list, tuple)) or len(got) != len(spec["value"]):
        return False
    item = spec.get("item_compare", "exact")
    return all(COMPARATORS[item](g, {**spec, "value": v}) for g, v in zip(got, spec["value"]))


def dict_exact(got, spec) -> bool:
    if not isinstance(got, dict) or set(got) != set(spec["value"]):
        return False
    item = spec.get("item_compare", "exact")
    return all(COMPARATORS[item](got[k], {**spec, "value": v}) for k, v in spec["value"].items())


def geo(got, spec) -> bool:
    try:
        lat1, lon1 = map(float, got)
        lat2, lon2 = map(float, spec["value"])
    except (TypeError, ValueError):
        return False
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    d = 2 * r * math.asin(math.sqrt(math.sin((p2 - p1) / 2) ** 2 +
                                    math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2))
    return d <= float(spec.get("max_m", 100))


def regex(got, spec) -> bool:
    return re.fullmatch(spec["value"], str(got).strip()) is not None


COMPARATORS = {"exact": exact, "text": text, "number": number, "date": date_, "datetime": datetime_, "enum": enum,
               "set": set_, "list_ordered": list_ordered, "dict_exact": dict_exact, "geo": geo, "regex": regex}


def compare_field(got, spec) -> bool:
    """Compare against spec["value"] and every alternative in spec["accept"]."""
    comparator = COMPARATORS[spec.get("compare", "exact")]
    candidates = [spec["value"], *spec.get("accept", [])]
    return any(comparator(got, {**spec, "value": candidate}) for candidate in candidates)
