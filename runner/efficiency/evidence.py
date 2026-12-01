"""Evidence-graph protocol (docs/evidence_protocol.md): load and validate a graph, check nodes against one step.

A graph is a YAML list of nodes:
    id:     "{4 digits}_{english_evidence_name}"
    from:   null for a leaf (only a tool call can reveal it), else the list of node ids it is derived from
    check:  {method: answer_match, value: <value | [alternatives]>}
          | {method: rule_check, script: rules/<name>.py}     # def check(step, state) -> bool
Ids run 0000, 0001, ... in file order (utils/renumber.py renumbers after edits). Every node has a check.
"""

import contextvars
import functools
import importlib.util
import json
import posixpath
import re
import sqlite3
import sys
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from pathlib import Path

import yaml

ID = re.compile(r"^\d{4}_[a-z0-9]+(?:_[a-z0-9]+)*$")
FIELDS = {"id", "from", "check"}


class StateUnavailable(Exception):
    """The run has no per-step snapshots, so a state rule cannot be evaluated."""


# ---------------------------------------------------------------- loading and validation

def load(path: Path) -> list[dict]:
    nodes = yaml.safe_load(path.read_text(encoding="utf-8"))
    for node in nodes:
        node.setdefault("from", None)
    return nodes


def validate(nodes: list[dict], base: Path) -> list[str]:
    problems, ids = [], []
    for i, node in enumerate(nodes):
        nid = str(node.get("id", "?"))
        extra = set(node) - FIELDS
        if extra:
            problems.append(f"{nid}: 未知字段 {sorted(extra)}")
        if not ID.match(nid):
            problems.append(f"{nid}: id 须为 4 位数字_英文小写名")
        elif int(nid[:4]) != i:
            problems.append(f"{nid}: 编号须从 0000 起按顺序递增（此处应为 {i:04d}）")
        if nid in ids:
            problems.append(f"{nid}: id 重复")
        ids.append(nid)
        check = node.get("check") or {}
        method = check.get("method")
        if method == "answer_match":
            if "value" not in check or set(check) != {"method", "value"}:
                problems.append(f"{nid}: answer_match 只写 value")
        elif method == "rule_check":
            if set(check) != {"method", "script"}:
                problems.append(f"{nid}: rule_check 只写 script")
            elif not (base / check["script"]).is_file():
                problems.append(f"{nid}: 找不到脚本 {check['script']}")
        else:
            problems.append(f"{nid}: check.method 须为 answer_match 或 rule_check")
    known = set(ids)
    for node in nodes:
        for src in node["from"] or []:
            if src not in known:
                problems.append(f"{node['id']}: from 引用了不存在的 {src}")
            elif ids.index(src) >= ids.index(node["id"]):
                problems.append(f"{node['id']}: from 须引用排在它前面的节点（{src}）")
    return problems


# ---------------------------------------------------------------- answer_match

def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\\n", " "))


# numeric noise. A numeric answer_match part was
# satisfied by any equal number anywhere in the output, including numbers that never show a fact of any task: the line
# numbers of a Python traceback, the exit status the tool appends, the metadata columns of an `ls -l` listing. Only
# such positions are masked (protocol: rather credit a redundant step than miss a real one); text parts are untouched.
_NOISE_TRACEBACK = re.compile(r'File "[^"\n]*", line \d+')       # traceback / SyntaxError frame: path and line number
_NOISE_PY_WARNING = re.compile(r'(?<![^\s"\'(])[^\s"\'()]*\.py:\d+(?=: [A-Z]\w*Warning: )')  # x.py:9: RuntimeWarning: ...
_NOISE_EXIT0 = re.compile(r"\(exit code 0\)")
_NOISE_EXIT1 = re.compile(r"\(exit code 1\)")
_PY_ERROR = re.compile(r'Traceback \(most recent call last\)|File "[^"\n]*", line \d+')
_LS_DATE = (r"(?:[A-Z][a-z]{2}\s+\d{1,2}\s+(?:\d{1,2}:\d{2}|\d{4})"                         # Nov 13 16:17 / Oct 31  2025
            r"|\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:\s+[+-]\d{4})?)")    # long-iso / full-iso
_NOISE_LS = re.compile(
    r"(?<!\S)(?P<meta>(?:total\s+\d+(?:\.\d+)?[KMGTPE]?\s+(?=[-dlcbpsD][rwxsStT-]{9}))?"
    r"[-dlcbpsD][rwxsStT-]{9}[.+@]?\s+\d+\s+\S+\s+(?:\S+\s+)?)"                 # mode, links, owner, group
    r"(?P<size>(?:\d+,\s*)?\d+(?:\.\d+)?[KMGTPE]?\s+)"                           # size (major, minor): kept
    r"(?P<date>" + _LS_DATE + r")")


def _blank(text: str, spans) -> str:
    if not spans:
        return text
    chars = list(text)
    for a, b in spans:
        chars[a:b] = " " * (b - a)
    return "".join(chars)


@functools.lru_cache(maxsize=256)
def mask_numeric_noise(text: str) -> str:
    """`text` with the numbers that never show a task fact blanked out (replaced by spaces, so offsets and the
    boundaries of the remaining numbers are unchanged); the same object when there is nothing to blank. Works on raw
    tool output and on norm()-ed text. Used by the numeric branch of answer_match; rules that match numbers themselves
    may call it too.

    Blanked:
      - Python traceback / SyntaxError frames `File "<path>", line N` (the path and N), and the source location of a
        Python warning `<path>.py:N: XxxWarning: ` (the echoed source line after a frame is kept: it may be a line of
        task-provided code);
      - the exit status the python / shell tool appends: `(exit code 0)` always; `(exit code 1)` only after a Python
        traceback or frame in the same text (the interpreter's status for an uncaught error). Other statuses are kept:
        the status of a task's own program can be a fact (tb4_rs_archive_clone: exit 70 / 74 / 75 ...);
      - `ls -l` style entries (default, long-iso and full-iso times; optional `total N` header right before an
        entry): the link count, owner and group, and the modification date / time. The mode string has no number; the
        file name is kept; the size is kept (an archive's / output file's size can be a fact, e.g. the encoded sizes in
        tb4_rs_archive_clone).
    Not blanked: array shapes / image sizes (data dimensions are facts: an npz's (1501, 80) grid, a raster's 515 x 543
    pixels, a canvas's 816 x 1056), `stat` output, `cat -n` / `grep -n` line numbers, table indexes."""
    spans = [m.span() for m in _NOISE_TRACEBACK.finditer(text)] if 'File "' in text else []
    if ".py:" in text:
        spans += [m.span() for m in _NOISE_PY_WARNING.finditer(text)]
    if "(exit code " in text:
        spans += [m.span() for m in _NOISE_EXIT0.finditer(text)]
        first = _PY_ERROR.search(text)
        if first:
            spans += [m.span() for m in _NOISE_EXIT1.finditer(text, first.end())]
    for m in _NOISE_LS.finditer(text):
        spans += [m.span("meta"), m.span("date")]
    return _blank(text, spans)


def _matches(part: str, text: str) -> bool:
    try:
        target = Decimal(part)
    except InvalidOperation:  # text: whitespace is ignored entirely (PDF line breaks split Chinese sentences)
        return re.sub(r"\s+", "", part) in re.sub(r"\s+", "", text)
    places = -target.as_tuple().exponent
    text = mask_numeric_noise(text)  # tracebacks, exit status, ls -l metadata (see the docstring)
    for m in re.finditer(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w])", text):
        token = m.group(0)
        if places > 0 and "." not in token:  # 26.00 must not match a bare 26 (line numbers, counts)
            continue
        value = Decimal(token)
        try:
            if value == target or (places > 0 and -value.as_tuple().exponent > places
                                   and value.quantize(target, ROUND_HALF_UP) == target):
                return True
        except InvalidOperation:  # a token longer than the decimal precision cannot round to the target
            continue
    return False


def answer_match(value, output: str, args: str) -> bool:
    alternatives = value if isinstance(value, list) else [value]
    for alt in alternatives:
        parts = [p.strip() for p in str(alt).split("&&")]
        if len(parts) == 1:
            if _matches(parts[0], output):
                return True
        elif all(_matches(p, output + " " + args) for p in parts) and any(_matches(p, output) for p in parts):
            return True
    return False


# ---------------------------------------------------------------- rule_check

class State:
    """The machine as it was right after one step, rebuilt from the run's snapshots/ folder, plus the run's steps so far.

    Layout (recorded in the task container, exported after the run): step_<n>/<absolute path>/... holds the files
    changed by step n, step_<n>/_manifest.json lists changed/deleted paths and the probe outputs after step n;
    step_final is taken after the run. Older runs stored workspace-relative paths directly under step_<n>/.
    """

    def __init__(self, snapshots: Path | None, step, gold_dir: Path, history=None, cache: dict | None = None):
        self.snapshots, self.step, self.gold_dir = snapshots, step, gold_dir
        # The run's steps as the labeller sees them, in order, from the first step up to and including this one
        # (never later steps). Rules may read earlier steps' tool/args/output, e.g. to find which step wrote an image
        # a read/zoom step views (helpers: runner/efficiency/provenance.py). cache: one dict per run, for such helpers.
        if history is not None:   # left unset otherwise: some rules test hasattr(state, "history") to pick a fallback
            self.history = tuple(history)
        self.cache = cache if cache is not None else {}

    def _require(self):
        if self.snapshots is None:
            raise StateUnavailable("no snapshots for this run")

    def _steps(self) -> list[Path]:
        def order(p: Path):
            tail = p.name[5:]
            return float("inf") if tail == "final" else int(tail)
        limit = float("inf") if self.step == "final" else self.step
        return sorted((p for p in self.snapshots.glob("step_*") if order(p) <= limit), key=order)

    def _manifest(self, step_dir: Path) -> dict:
        path = step_dir / "_manifest.json"
        return json.loads(path.read_text()) if path.exists() else {}

    @property
    def changed(self) -> list[str]:
        """Files this step created or modified (absolute paths in the task container)."""
        self._require()
        return self._manifest(self.snapshots / f"step_{self.step}").get("changed", [])

    def path(self, rel: str) -> Path | None:
        """The file as it was after this step, or None if it did not exist. `rel` is workspace-relative or absolute."""
        self._require()
        remote = posixpath.normpath(rel if rel.startswith("/") else "/workspace/" + rel)
        keys = [remote.lstrip("/"), remote.removeprefix("/workspace/")]   # current layout, older layout
        for step_dir in reversed(self._steps()):
            deleted = self._manifest(step_dir).get("deleted", [])
            if remote in deleted or keys[1] in deleted:
                return None
            for key in keys:
                if (step_dir / key).is_file():
                    return step_dir / key
        return None

    def text(self, rel: str) -> str | None:
        path = self.path(rel)
        return path.read_text(encoding="utf-8-sig", errors="replace") if path else None

    def probe(self, name: str) -> str | None:
        """Output of the task's probe command `name` run in the task container right after this step."""
        self._require()
        for step_dir in reversed(self._steps()):
            probes = self._manifest(step_dir).get("probes") or {}
            if name in probes:
                return probes[name]["output"]
        return None

    def sql(self, rel: str, query: str, params: tuple = ()) -> list[tuple]:
        path = self.path(rel)
        if path is None:
            return []
        con = sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True)
        try:
            return con.execute(query, params).fetchall()
        finally:
            con.close()


_RULES: dict[Path, object] = {}


def _owning_task(path: Path, cache: dict) -> Path | None:
    """The task directory (the nearest ancestor holding task.yaml) a file or folder belongs to, if any."""
    for parent in [path, *path.parents]:
        if parent in cache:
            return cache[parent]
        if (parent / "task.yaml").is_file():
            cache[parent] = parent
            return parent
    return None


def isolate_task(task_dir: Path) -> None:
    """Forget helper modules and import paths that belong to OTHER tasks before scoring this one in the same process.

    Rule and checker modules share helper names across tasks (_wb, checker, components, ...) and put their own folders
    on sys.path; without this, the second task of a batch (`python -m runner run --task a,b`) silently imports the
    first task's helper of the same name, and its evidence labelling fails or mislabels steps."""
    cache: dict = {}
    task_dir = Path(task_dir).resolve()
    task_dir = _owning_task(task_dir, cache) or task_dir  # accept any path inside the task (e.g. its gold/ folder)
    for name, module in list(sys.modules.items()):
        file = getattr(module, "__file__", None)
        if file:
            owner = _owning_task(Path(file).resolve().parent, cache)
            if owner is not None and owner != task_dir:
                del sys.modules[name]
    sys.path[:] = [p for p in sys.path
                   if not p or (owner := _owning_task(Path(p).resolve(), cache)) is None or owner == task_dir]


# a task whose rules match text themselves opts in to the denial guard with a file named
# <prefix>mask_denials.txt in its rules/ folder (written by its graph driver, e.g. rules/gf_mask_denials.txt); its rules
# then see the step with the text the step itself denies masked (denial.mask_step: "It is FALSE that Adams 220",
# "<x> is incorrect", "Ethiopia is NOT rgb(254, 153, 41)")
DENIAL_MARKER = "mask_denials.txt"
_MASKED_DIRS: dict = {}


def rule_check(script: Path, step: dict, state: State) -> bool:
    # Switching tasks removes this directory from sys.path. Restore it even
    # for cached rules: check() may import a task-local helper lazily.
    if str(script.parent) not in sys.path:
        sys.path.insert(0, str(script.parent))
    if script not in _RULES:
        spec = importlib.util.spec_from_file_location(f"rule_{script.stem}", script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _RULES[script] = module.check
    if script.parent not in _MASKED_DIRS:
        _MASKED_DIRS[script.parent] = any(p.name.endswith(DENIAL_MARKER) for p in script.parent.glob("*" + DENIAL_MARKER))
    if _MASKED_DIRS[script.parent]:
        step = _denial().mask_step(step)
    token = _RULE_STATE.set(state)
    try:
        return bool(_RULES[script](step, state))
    finally:
        _RULE_STATE.reset(token)


_RULE_STATE = contextvars.ContextVar("teb_rule_state", default=None)


def current_rule_state():
    """The State passed to the rule_check now running (None outside one)."""
    return _RULE_STATE.get()


_DENIAL = None


def _denial():
    """runner/efficiency/denial.py (imported lazily: it imports this module back for affirmed())."""
    global _DENIAL
    if _DENIAL is None:
        name = "denial" if "denial" in sys.modules and getattr(sys.modules["denial"], "__file__", "") == \
            str(Path(__file__).resolve().parent / "denial.py") else "_teb_efficiency_denial"
        mod = sys.modules.get(name)
        if mod is None:
            spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent / "denial.py")
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            spec.loader.exec_module(mod)
        _DENIAL = mod
    return _DENIAL


_ARGS_JSON: dict = {}


def _args_json(step: dict) -> str:
    """json.dumps of the step's args, one string object per step (denial.py caches its analysis per text object)."""
    hit = _ARGS_JSON.get(id(step))
    if hit is None or hit[0] is not step or hit[1] is not step.get("args"):
        if len(_ARGS_JSON) > 256:
            _ARGS_JSON.clear()
        hit = _ARGS_JSON[id(step)] = (step, step.get("args"), json.dumps(step.get("args"), ensure_ascii=False))
    return hit[2]


def node_hit(node: dict, step: dict, state: State, base: Path) -> bool:
    check = node["check"]
    if check["method"] == "answer_match":
        output = step.get("output") or ""
        # a value the step's own text denies does not count ("<value> is incorrect", "NOT <value>",
        # "It is FALSE that <value>"); only model-authored tools (python / shell / calculator / write / edit) and only
        # denial words the model typed itself - see denial.py
        parts = _denial().value_parts(check["value"])
        output = _denial().mask(step, output, parts)
        if step.get("tool") == "read":  # drop the tool's own framing (line numbers, footers): not file content
            output = re.sub(r"(?m)^\d+: ", "", output)
            output = re.sub(r"\((?:End of file|Showing|Output capped)[^)]*\)|\(\d+ entries\)", "", output)
        output = norm(output)
        args = _args_json(step)
        if step.get("tool") in _denial().AUTHORED_TOOLS and isinstance(step.get("args"), dict):
            # the step's own text (code, command, written content) line by line: a value it only names inside its own
            # denial ("print('The following statement is incorrect: Male 1952-05-20')") does not count either
            masked = {k: (_denial().mask(step, v, parts) if isinstance(v, str) else v) for k, v in step["args"].items()}
            if any(masked[k] is not step["args"][k] for k in masked):
                args = json.dumps(masked, ensure_ascii=False)
        args = norm(args)
        return answer_match(check["value"], output, args)
    return rule_check(base / check["script"], step, state)
