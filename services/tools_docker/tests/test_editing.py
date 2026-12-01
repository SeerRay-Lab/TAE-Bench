"""edit replacement semantics, mirroring opencode 1.18.31 edit.ts replacers."""

import pytest

from teb_tools.core import editing
from teb_tools.core.errors import ToolError


def test_exact_unique():
    assert editing.replace("a = 1\nb = 2\n", "b = 2", "b = 3") == ("a = 1\nb = 3\n", 1)


def test_line_trimmed_match_keeps_file_indentation_span():
    content = "def f():\n    return 1\n"
    # not a substring (6 spaces vs 4): only the line-trimmed replacer matches, and it replaces the whole line
    assert editing.replace(content, "      return 1", "    return 2")[0] == "def f():\n    return 2\n"


def test_block_anchor_tolerates_changed_middle_line():
    content = "start\n  alpha one\n  beta two\n  gamma three\nend\n"
    find = "start\n  alpha one\n  beta 2\n  gamma three\nend"
    assert editing.replace(content, find, "replaced")[0] == "replaced\n"


def test_whitespace_normalized():
    assert editing.replace("x  =   compute( a,  b )\n", "x = compute( a, b )", "y")[0] == "y\n"


def test_indentation_flexible():
    content = "class A:\n        def f(self):\n            return 1\n"
    find = "def f(self):\n    return 1"
    assert "return 9" in editing.replace(content, find, "def f(self):\n    return 9")[0]


def test_escape_normalized():
    assert editing.replace('print("a\\nb")\n', 'print("a\\\\nb")', "print(1)")[0] == "print(1)\n"


def test_multiple_matches_fail_without_replace_all():
    with pytest.raises(ToolError) as exc:
        editing.replace("same\nother\nsame\n", "same", "x")
    assert exc.value.code == "EDIT_MULTIPLE_MATCHES"


def test_replace_all():
    assert editing.replace("same\nother\nsame\n", "same", "x", replace_all=True) == ("x\nother\nx\n", 2)


def test_not_found():
    with pytest.raises(ToolError) as exc:
        editing.replace("abc\n", "zzz", "y")
    assert exc.value.code == "EDIT_NO_MATCH"


def test_identical_strings_rejected():
    with pytest.raises(ToolError) as exc:
        editing.replace("abc\n", "abc", "abc")
    assert exc.value.code == "INVALID_ARGS"


def test_disproportionate_match_refused():
    content = "head\n" + "".join(f"body {i}\n" for i in range(20)) + "tail\n"
    with pytest.raises(ToolError) as exc:
        editing.replace(content, "head\nbody 0\ntail", "x")
    assert exc.value.code == "EDIT_NO_MATCH"
