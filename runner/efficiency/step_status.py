"""What a python / shell step is known to have executed. Helpers for rule scripts; the labeller
itself does not call them.

did_nothing(step): the step's program died on an import before running anything else - the uncaught exception came
from an import statement and every module-level statement before it is inert (an import, a def / class, a docstring,
`pass`, an assignment of a literal); nothing was printed before the traceback. Such a step printed, wrote and computed
nothing, so a rule that reads the step's own code for an ACTION ("the program crops X and saves it", "it wrote the
image a later step views") must not credit it. A rule about a FACT the model typed into its code (a transcribed
position, a chosen frame id) is a different matter: the model did state the fact, whether or not the program ran.
Read: a python-tool program (/tmp/teb_*.py frames) and a shell command that is one python heredoc / -c program,
optionally after `cd ... &&`; anything else returns False."""
import ast
import re

_EXIT_FAILED = re.compile(r"\(exit code (?!0\))-?\d+\)\s*$")
_TB_HEAD = re.compile(r"Traceback \(most recent call last\):\s*\n\s*File \"([^\"\n]+)\", line (\d+), in <module>")
_SHELL_PY = re.compile(r"^\s*(?:cd\s+[^;&|\n]+?\s*&&\s*)?(?:\S*/)?python[\d.]*\s+(?:-\s*)?(?:<<-?\s*['\"]?(\w+)['\"]?\s*\n"
                       r"(.*?)\n\s*\1\s*$|-c\s+(\"(?:[^\"\\]|\\.)*\"|'[^']*')\s*$)", re.S)


def process_failed(step):
    """The python / shell tool reported a non-zero exit status for the step's process."""
    return step.get("tool") in ("python", "shell") and bool(_EXIT_FAILED.search((step.get("output") or "")[-200:]))


def _inert(stmt):
    if isinstance(stmt, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Pass)):
        return True
    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
        return True
    if isinstance(stmt, (ast.Assign, ast.AnnAssign)) and stmt.value is not None:
        try:
            ast.literal_eval(stmt.value)
            return True
        except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
            return False
    return False


def did_nothing(step):
    if not process_failed(step):
        return False
    out = step.get("output") or ""
    m = _TB_HEAD.search(out)
    if not m or out[:m.start()].strip():
        return False
    where, line = m.group(1), int(m.group(2))
    args = step.get("args") if isinstance(step.get("args"), dict) else {}
    code = None
    if step.get("tool") == "python" and re.fullmatch(r"/tmp/teb_\w+\.py", where):
        code = args.get("code")
    elif step.get("tool") == "shell" and where in ("<stdin>", "<string>"):
        sm = _SHELL_PY.match(str(args.get("command") or ""))
        if sm and where == "<stdin>" and sm.group(2) is not None:
            code = sm.group(2)
        elif sm and where == "<string>" and sm.group(3) is not None:
            code = sm.group(3)[1:-1]
    if not isinstance(code, str):
        return False
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return False
    for stmt in tree.body:
        end = getattr(stmt, "end_lineno", None) or stmt.lineno
        if stmt.lineno <= line <= end:
            return isinstance(stmt, (ast.Import, ast.ImportFrom))
        if not _inert(stmt):
            return False
    return False
