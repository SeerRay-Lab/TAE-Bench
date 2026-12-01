"""Enabling credit: a step whose product an 有效 step uses is 有效 too.

After every step has been matched against the evidence graph, a step labelled 冗余 becomes 有效
when an 有效 step later in the run depends on it in one of two ways:

  writes   it wrote a file that the later 有效 step uses: runs it (python3 x.py, python -m, bash x.sh - whose own
           commands are followed -, runpy.run_path), imports it (directly or through modules the run wrote), reads,
           loads, copies, converts, archives or views it, or reads through a glob pattern (with a known directory,
           feeding a call that reads files) or a shell `for f in <files>` loop handing each file to a reader. Files a
           step produced without naming them count too: an archive extracted into a directory (unzip -d, tar -x -C,
           zipfile / shutil extraction), a document converted into an output directory (soffice --convert-to), a
           LibreOffice document saved in place (UNO store()).
  creates  it created (mkdir / makedirs) a directory the run had not seen before, and the later 有效 step writes or
           reads a file in it (a step whose process died with a traceback created only what the code
           before the failing statement, or its snapshot, shows - see credit(failed_gate=...)). Only the most recent writer of that file
           before the use is credited, since an earlier version that was overwritten never reached the consumer. When
           that writer only patched the file in place (an edit, sed -i, >>, tee -a, a read-modify-write), the most recent
           full write before it is credited as well, since the content came from there; edits in between are not. When
           the most recent writer is uncertain (a step that failed part-way, a re-run of a script whose content is
           unknown, an identical re-run, a write behind an "already exists" check) or the file was deleted after it,
           nobody is credited. A tool output the harness cut short and saved to _teb/outputs/step_N.txt counts as written
           by step N.
  reveals  it listed a directory (ls / find / tree / ls -R, the glob tool, read of a directory, os.listdir / os.walk /
           glob / iterdir) and is the first step to show an entry of that directory which the later 有效 step uses:
           the name is not in the task prompt, no earlier step showed or mentioned it, the listing's own arguments do
           not name it, and the entry is part of the task's starting workspace (its materials) or at least not
           something the run wrote or created itself before using it.

A step credited this way counts as a consumer in turn (a script is written, run to produce a data file, and a later step
loads that file and prints the needed fact: all three are 有效). Credit always needs an 有效 consumer. A crop nobody looks
at, a script whose runs all fail or feed nothing 有效, and a listing whose entries nobody uses all stay 冗余. Steps
labelled 错误 or 重复 are never credited and never consume (an identical repeat of a write passes its credit to the
original call).

"Uses" is decided on structure, not on text. Python is parsed (ast): a path counts only when an expression evaluates to
exactly that path (literal strings, simple variables, f-strings, % / format / joins of them, literal lists, tuples and
dicts of them while unchanged, loops and comprehensions over those or small ranges, calls of functions defined in the
same code with their known arguments, os.chdir) and is handed to something other than print / logging / a path test / a
path constructor / a string method. Control flow is followed: a condition (an if, a conditional expression, a
comprehension filter) whose value is known from those values picks its branch; otherwise names bound differently in the
branches are unknown, and what only some branches do (reads, imports, commands, writes) is not known to have happened -
except that the body of a one-armed if and of a try counts as run (the `if os.path.exists(p): load(p)` idiom). A loop
that can break, return, raise or exit keeps only what every row does, and `if <unknown>: continue` makes the rest of the
row conditional; a glob counts as read only when every row of a loop over it reads the row itself (not a file derived
from it; one element picked by index, pop() or max / min reads one file, not all). Functions called by name are analysed
at each call (defaults as evaluated at the definition; globals and containers they change stay changed); methods of a
class that code which can run refers to, and functions passed as values, are analysed once where they are defined (in
the branch they are defined in), arguments unknown, and imports inside methods do not count (lazy imports). Imports
count when the module (or package submodule, or relative import inside a package) resolves to the file on the
importer's search path (a script's own directory, the working directory for inline code and python -m, sys.path
additions); an imported module file runs its module-level code plus only the functions and classes importers use
(`from m import f`, `m.f`; all after `import *`); python -m mod runs mod as the main program; a module name that
resolves to files the run wrote in two directories of one process's search path loads nothing. Shell commands are split into commands; arguments of readers and interpreters count, while
arguments of rm / mkdir / echo / test / stat / ls / find, loop headers, exclusion patterns and redirect or tee targets do
not; `cd` moves the working directory for the commands after it (`cd $VAR`, `cd ~`, `cd -`, popd, a cd after || or
inside an if / loop body make it unknown; a cd inside ( ... ) ends with it). Deleting the file, a directory above it, or a
wildcard matching either (rm, find -delete / -exec rm, ls | xargs rm, a Python loop removing every entry or every glob
match), between writer and user, blocks credit. A listing that came back empty, or reported the directory missing, is no
evidence the directory existed. A step that cannot be analysed makes the run-written files it names uncertain.
Wildcards match one path segment each (`**` any number). Nothing is executed. Anything not modelled is not followed (an
unknown working directory makes relative paths unknown), so a miss withholds credit; it never invents a dependency.

    credit(steps, rows, prompt, gold_dir=None) -> {row index: [{"step": consumer step number, "via": "writes <path>" | "creates <dir>" | "reveals <path>"}]}
"""
import ast
import json
import posixpath
import re
import shlex
from pathlib import Path

from provenance import _Trace, _key, _out_json

WS = "/workspace"
INPUT_ARG_KEYS = ("path", "filePath", "file_path", "file", "image", "image_path", "src", "input", "audio", "pdf", "source")
OUTPUT_ARG_KEYS = ("out_path", "output_path", "save_to", "out", "output", "dest", "destination")
_FAILED = re.compile(r"Traceback \(most recent call last\)|\(exit code [1-9]\d*\)|exit code: [1-9]")
_HEREDOC_PY = re.compile(r"python[\d.]*[ \t]+(?:-[ \t]*)?<<-?[ \t]*['\"]?(\w+)['\"]?[ \t]*\n(.{0,400000}?)\n[ \t]*\1\b", re.S)
_HEREDOC_ANY = re.compile(r"(?<![^\s;&|>(])<<-?[ \t]*['\"]?(\w+)['\"]?([^\n]{0,2000})\n(.{0,400000}?)\n[ \t]*\1\b", re.S)
_PYC = re.compile(r"python[\d.]*[ \t]+-c[ \t]+(\"(?:[^\"\\]|\\.){0,200000}\"|'[^']{0,200000}')", re.S)
_SPLIT = re.compile(r"(?:&&|\|\||;|(?<!\|)\|(?!\|)|\n|(?<![>&\d])&(?![>&]))")
_TRUNCATED = re.compile(r"\(Output truncated:[^)]{0,300}?Full output saved to (\S+?);")
# A process that died with a traceback (see _Run.died / _Run.ran_mkdirs)
_TRACEBACK = re.compile(r"Traceback \(most recent call last\)")
_EXIT_NONZERO = re.compile(r"\(exit code [1-9]\d*\)|exit code: [1-9]")
_TB_MODULE_FRAME = re.compile(r'File "([^"\n]+)", line (\d+), in <module>')
_INTERP_CALL = re.compile(r"(?:^|(?<=[\s;&|(`]))(?:[^\s;&|()`]*/)?python[\d.]*(?=[\s;&|)`]|$)")
_NEWLINE = re.compile(r"\r\n|\r|\n")
_PATHLIKE = re.compile(r"^(?! )[^\t\n\r<>|*?\"'`;&$(){}\[\]]+(?<! )$")
_EXT = re.compile(r"\.[A-Za-z][A-Za-z0-9]{0,5}$")

_WRITE_METHODS = {"save", "savefig", "to_csv", "to_parquet", "to_json", "to_excel", "to_pickle", "to_feather", "to_hdf",
                  "to_html", "to_latex", "to_markdown", "to_stata", "to_xml", "to_netcdf", "to_file", "write_image",
                  "write_html", "imsave", "save_as", "savemat", "write_csv", "write_parquet", "write_ipc"}
_WRITE_FUNCS_ARG0 = {"np.save", "numpy.save", "np.savez", "numpy.savez", "np.savez_compressed", "numpy.savez_compressed",
                     "np.savetxt", "numpy.savetxt", "cv2.imwrite", "imageio.imwrite", "iio.imwrite", "imageio.v3.imwrite",
                     "plt.imsave", "matplotlib.pyplot.imsave", "sf.write", "soundfile.write", "wavfile.write",
                     "scipy.io.wavfile.write", "sio.savemat", "scipy.io.savemat", "tifffile.imwrite", "imwrite",
                     "savemat", "wav.write", "pd.ExcelWriter", "ExcelWriter"}
_WRITE_FUNCS_ARG1 = {"torch.save", "joblib.dump", "nib.save", "nibabel.save", "shutil.copy", "shutil.copy2",
                     "shutil.copyfile", "shutil.move", "os.rename", "os.replace", "copyfile", "copy2", "move"}
_MODE_OPENERS = {"h5py.File", "zipfile.ZipFile", "ZipFile", "tarfile.open", "gzip.open", "bz2.open", "lzma.open"}
_READ_FUNCS = {"np.load", "numpy.load", "np.loadtxt", "np.genfromtxt", "np.fromfile", "Image.open", "PIL.Image.open",
               "cv2.imread", "imageio.imread", "iio.imread", "imageio.v3.imread", "plt.imread", "mpimg.imread", "json.load",
               "pickle.load", "torch.load", "joblib.load", "nib.load", "nibabel.load", "sf.read", "soundfile.read",
               "wavfile.read", "librosa.load", "fitz.open", "pymupdf.open", "pdfplumber.open", "PdfReader", "h5py.File",
               "xr.open_dataset", "tifffile.imread", "runpy.run_path", "openpyxl.load_workbook", "load_workbook",
               "sio.loadmat", "scipy.io.loadmat", "loadmat", "yaml.safe_load", "tomllib.load", "exec", "open",
               "io.open", "codecs.open"}
_NONREAD_FUNCS = {"print", "os.path.exists", "os.path.isfile", "os.path.isdir", "os.path.islink", "os.path.getsize",
                  "os.path.getmtime", "os.path.basename", "os.path.dirname", "os.path.splitext", "os.path.split",
                  "os.path.relpath", "len", "repr", "logging.info", "logging.debug", "logging.warning", "log", "warn",
                  "warnings.warn", "sys.stdout.write", "sys.stderr.write", "re.sub", "re.match", "re.search",
                  "re.findall", "re.compile", "isinstance", "hash", "hashlib.md5", "hashlib.sha256", "str", "os.stat",
                  "os.lstat", "Path", "pathlib.Path", "PurePath", "PosixPath", "os.path.join", "posixpath.join",
                  "os.path.abspath", "os.path.normpath", "os.fspath", "sorted", "list", "set", "tuple", "enumerate",
                  "zip", "map", "filter"}
_NONREAD_ATTRS = {"replace", "split", "rsplit", "strip", "lstrip", "rstrip", "startswith", "endswith", "format", "join",
                  "lower", "upper", "encode", "find", "rfind", "index", "count", "append", "extend", "insert", "add",
                  "exists", "is_file", "is_dir", "with_suffix", "with_name", "relative_to", "match", "info", "debug",
                  "warning", "error", "write", "set_title", "set_xlabel", "set_ylabel", "title", "xlabel", "ylabel",
                  "text", "annotate", "suptitle", "legend", "stat", "lstat", "resolve", "absolute", "joinpath"}
_GUARD_ATTRS = {"exists", "is_file", "isfile", "isdir", "is_dir", "lexists"}
_MISSING = object()
_PICK_FUNCS = {"max", "min", "next", "random.choice", "choice", "random.sample", "functools.reduce", "reduce"}
_MUTATORS = {"pop", "remove", "clear", "update", "setdefault", "insert", "append", "extend", "sort", "reverse", "popitem",
             "discard", "add"}
_DELETE = {"os.remove", "os.unlink", "shutil.rmtree", "os.rmdir", "os.removedirs", "rmtree", "send2trash"}
_MKDIR = {"os.makedirs", "os.mkdir", "makedirs"}
_LIST_FUNCS = {"os.listdir": False, "listdir": False, "os.scandir": False, "scandir": False, "os.walk": True, "walk": True}
_GLOB_FUNCS = {"glob.glob", "glob.iglob", "glob", "iglob"}
_SUBPROCESS = {"subprocess.run", "subprocess.call", "subprocess.check_call", "subprocess.check_output", "subprocess.Popen",
               "os.system", "os.popen", "sp.run", "sp.check_output", "check_output", "run"}
_SH_DELETE = {"rm", "unlink", "rmdir", "shred"}
_SH_SILENT = {"echo", "printf", "touch", "true", "false", "test", "[", "[[", "export", "set", "unset", "sleep", "kill",
              "wait", "trap", "exit", "return", "source", ".", "alias", "type", "which", "command", "hash", "pwd", "date",
              "chmod", "chown", "printenv", "env", "basename", "dirname", "realpath", "readlink", "seq", "ps", "pgrep",
              "nproc", "free", "df", "uname", "whoami", "id", "hostname", "pip", "pip3", "apt", "apt-get", "conda",
              "stat", "file", "done", "fi", "esac", "}", ")", "local", "declare", "read", "shift", "break", "continue"}
_SH_KEYWORDS = {"if", "elif", "while", "until", "then", "do", "else", "!", "{", "(", "time"}
_SH_LISTING = {"ls", "find", "tree", "du"}
_SH_INTERPRETERS = re.compile(r"^(?:python[\d.]*|bash|sh|zsh|Rscript|node|ruby|julia|octave|perl|php|lua)$")
_SH_PREFIX = {"sudo", "nohup", "nice", "stdbuf", "exec"}
_PDFTOTEXT_VALUED = {"-f", "-l", "-r", "-x", "-y", "-W", "-H", "-opw", "-upw", "-enc", "-eol", "-fixed"}


def _args(step):
    a = step.get("args")
    if isinstance(a, str):
        try:
            a = json.loads(a)
        except (ValueError, RecursionError):
            return {}
    return a if isinstance(a, dict) else {}


def _out(step):
    o = step.get("output")
    if isinstance(o, str):
        return o
    try:
        return json.dumps(o, ensure_ascii=False) if o is not None else ""
    except (ValueError, TypeError, RecursionError):
        return ""


def _abs_dir(rel_or_abs):
    """a _key() result as an absolute directory (for working-directory purposes)."""
    if not rel_or_abs or rel_or_abs == ".":
        return WS
    return rel_or_abs if rel_or_abs.startswith("/") else posixpath.normpath(WS + "/" + rel_or_abs)


def _cwd(a):
    c = a.get("workdir") or a.get("cwd") or WS
    if not isinstance(c, str) or not c:
        return WS
    return c if c.startswith("/") else _abs_dir(_key(c))


def _resolve(s, cwd):
    """workspace-relative / absolute key of path `s`; None when it is relative and the working directory is unknown."""
    if not isinstance(s, str) or not s:
        return None
    if cwd is None and not s.startswith("/"):
        return None
    return _key(s, cwd or WS) or None


def _pathlike(s):
    return isinstance(s, str) and 0 < len(s) < 400 and _PATHLIKE.match(s) is not None and \
        ("/" in s.strip("/") or _EXT.search(s) is not None) and re.search(r"[A-Za-z]", s) is not None and \
        not re.match(r"[a-z]+://", s)


def _glob_regex(pattern):
    """a rooted glob (workspace-relative or absolute) -> regex; * and ? stay within one path segment, ** spans segments."""
    out, i = [], 0
    while i < len(pattern):
        c = pattern[i]
        if pattern.startswith("**/", i):
            out.append("(?:[^/]+/)*")
            i += 3
            continue
        if pattern.startswith("**", i):
            out.append(".*")
            i += 2
            continue
        if c == "*":
            out.append("[^/]*")
        elif c == "?":
            out.append("[^/]")
        elif c == "[":
            j = pattern.find("]", i + 2)
            body = pattern[i + 1:j] if j > 0 else ""
            if not body or body == "!":
                out.append(re.escape(c))
            else:
                out.append("[" + ("^" + re.escape(body[1:]) if body.startswith("!") else re.escape(body)) + "]")
                i = j
        else:
            out.append(re.escape(c))
        i += 1
    try:
        return re.compile("".join(out) + r"\Z")
    except re.error:
        return None


def _wild(s):
    return isinstance(s, str) and any(ch in s for ch in "*?[")


def _rooted_pattern(pat, cwd):
    """None unless the pattern has a literal first directory and a letter or digit in its last segment."""
    if not _wild(pat) or not re.search(r"[A-Za-z0-9]", posixpath.basename(pat)):
        return None
    full = _resolve(pat, cwd)
    if not full or full == "." or _wild(full.lstrip("/").split("/")[0]):
        return None
    return _glob_regex(full)


def _static_dir(pat):
    static = re.split(r"[*?\[]", pat, 1)[0]
    return posixpath.dirname(static) or "."


# ------------------------------------------------------------------------------------------------ Python
def _dotted(f):
    parts = []
    while isinstance(f, ast.Attribute):
        parts.append(f.attr)
        f = f.value
    if isinstance(f, ast.Name):
        parts.append(f.id)
        return ".".join(reversed(parts))
    return None


def _mode_of(c, pos):
    m = c.args[pos] if len(c.args) > pos else next((k.value for k in c.keywords if k.arg == "mode"), None)
    return m.value if isinstance(m, ast.Constant) and isinstance(m.value, str) else "r"


def _is_read_call(c):
    f = _dotted(c.func)
    attr = c.func.attr if isinstance(c.func, ast.Attribute) else None
    if f in ("open", "io.open", "codecs.open") or f in _MODE_OPENERS:
        return not re.search(r"[wxa]", _mode_of(c, 1))
    if attr == "open" and f not in _READ_FUNCS:
        return not re.search(r"[wxa]", _mode_of(c, 0))
    return f in _READ_FUNCS or (attr is not None and (attr in ("read_text", "read_bytes", "open") or
                                re.match(r"(?:read_|load|imread|open_dataset|loadmat|loadtxt|genfromtxt|fromfile)", attr)))


def _reads_in(nodes):
    for n in nodes:
        if isinstance(n, list):
            if _reads_in(n):
                return True
        elif any(isinstance(x, ast.Call) and _is_read_call(x) for x in ast.walk(n)):
            return True
    return False


def _flows(n):
    """the nodes of an argument through which a whole collection reaches the call: not below a subscript or a call that
    picks one element (files[-1], max(glob(...), key=...), next(iter(...)) read one file, not all of them)."""
    stack = [n]
    while stack:
        x = stack.pop()
        if isinstance(x, ast.Subscript) or (isinstance(x, ast.Call) and (_dotted(x.func) in _PICK_FUNCS or (
                isinstance(x.func, ast.Attribute) and x.func.attr in ("pop", "popleft", "popitem")))):
            continue
        yield x
        stack.extend(ast.iter_child_nodes(x))


def _level(stmts):
    """the nodes of a loop body at this loop's level: (node, inside a nested loop), not entering function / class bodies."""
    stack = [(s, False) for s in stmts]
    while stack:
        x, inner = stack.pop()
        yield x, inner
        if isinstance(x, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            continue
        if isinstance(x, (ast.For, ast.AsyncFor, ast.While)):
            stack.extend((c, True) for c in x.body)          # a break there ends the nested loop
            stack.extend((c, inner) for c in x.orelse)       # a break in its else clause ends ours
        else:
            stack.extend((c, inner) for c in ast.iter_child_nodes(x))


_EXIT_FUNCS = ("sys.exit", "exit", "quit", "os._exit")


def _stops(stmts):
    """a break of this loop, a return, a raise or sys.exit() can end it early (so later rows may never run)."""
    return any(isinstance(x, (ast.Return, ast.Raise)) or (isinstance(x, ast.Break) and not inner) or
               (isinstance(x, ast.Call) and _dotted(x.func) in _EXIT_FUNCS) for x, inner in _level(stmts))


_PASS_THROUGH = {"str", "Path", "pathlib.Path", "os.fspath", "os.path.abspath", "os.path.realpath", "os.path.normpath"}


def _every_row(stmts, pred, targets=None):
    """a call satisfying pred(call) runs on every row of the loop: not after a continue, not only behind a filtering if
    (an existence test is not a filter) or in an exception handler. With targets (the loop variable names), the call
    must take the row itself (the variable, or a name bound from it by str() / Path()), not a file derived from it."""
    stores = {}
    for st in stmts:
        for x in ast.walk(st):
            if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Store):
                stores[x.id] = stores.get(x.id, 0) + 1
    passthrough = set()
    for st in stmts:                # f = str(f) / p = Path(p) at the top of the body keeps the row
        if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
            v = st.value
            while isinstance(v, ast.Call) and _dotted(v.func) in _PASS_THROUGH and len(v.args) == 1:
                v = v.args[0]
            if isinstance(v, ast.Name) and v.id == st.targets[0].id and st.value is not v:
                passthrough.add(v.id)
    rowish = {n for n in (targets or ()) if not stores.get(n) or (n in passthrough and stores.get(n) == 1)}
    if targets is not None:
        for st in stmts:                    # p2 = Path(p) / q = str(p) at the top of the body
            if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                v = st.value
                while isinstance(v, ast.Call) and _dotted(v.func) in _PASS_THROUGH and len(v.args) == 1:
                    v = v.args[0]
                if isinstance(v, ast.Name) and v.id in rowish and stores.get(st.targets[0].id) == 1:
                    rowish.add(st.targets[0].id)

    def takes_row(c):
        if targets is None:
            return True
        cands = list(c.args) + [k.value for k in c.keywords]
        if isinstance(c.func, ast.Attribute):
            cands.append(c.func.value)      # p.read_text(), Image.open is a module attribute and harmless here
        for a in cands:
            while isinstance(a, ast.Call) and _dotted(a.func) in _PASS_THROUGH and len(a.args) == 1:
                a = a.args[0]
            if isinstance(a, ast.Name) and a.id in rowish:
                return True
        return False

    stack = list(stmts)
    found = False
    while stack:
        x = stack.pop()
        if isinstance(x, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            continue
        if isinstance(x, ast.Continue):
            return False
        if isinstance(x, ast.If) and not _guard_test(x.test):
            stack.append(x.test)
            continue
        if isinstance(x, ast.Try):
            stack.extend(x.body)
            continue
        if isinstance(x, ast.IfExp):
            stack.append(x.test)
            continue
        if isinstance(x, ast.Call) and pred(x) and takes_row(x):
            found = True
        stack.extend(ast.iter_child_nodes(x))
    return found


def _is_delete_call(c):
    return _dotted(c.func) in _DELETE or (isinstance(c.func, ast.Attribute) and c.func.attr in ("unlink", "rmdir")
                                          and _dotted(c.func) not in _DELETE)


def _target_names(target):
    return {n.id for n in ast.walk(target) if isinstance(n, ast.Name)}


class _Unparsable(Exception):
    """the code does not parse: it never ran"""


def _is_glob_call(n):
    if not isinstance(n, ast.Call):
        return False
    f = _dotted(n.func)
    return f in _GLOB_FUNCS or (isinstance(n.func, ast.Attribute) and n.func.attr in ("glob", "rglob") and f not in _GLOB_FUNCS) \
        or (f in ("sorted", "list") and n.args and _is_glob_call(n.args[0]))


def _exits(body):
    return bool(body) and isinstance(body[-1], (ast.Continue, ast.Break, ast.Return, ast.Raise)) or \
        bool(body) and isinstance(body[-1], ast.Expr) and isinstance(body[-1].value, ast.Call) and \
        _dotted(body[-1].value.func) in _EXIT_FUNCS


def _guard_test(test):
    for x in ast.walk(test):
        if isinstance(x, ast.Call):
            if isinstance(x.func, ast.Attribute) and x.func.attr in _GUARD_ATTRS:
                return True
            if (_dotted(x.func) or "").split(".")[-1] in _GUARD_ATTRS:
                return True
    return False


class _Py(ast.NodeVisitor):
    """Paths a piece of Python reads, writes, deletes, creates and lists, when they evaluate to known strings."""
    MAX_VALUES = 64
    UNKNOWN = object()

    def __init__(self, code, cwd, script_dir=None, argv=None, main=True, exported=None):
        """main: the code runs as a program (step code, a script); else it is an imported module, whose functions and
        classes count only when an importer uses them: exported = the names importers use (None: not known - all)."""
        self.cwd, self.env, self.lists, self.dicts, self.script_dir = cwd, {}, {}, {}, script_dir
        self.env["__name__"] = ["__main__" if main else "__imported__"]
        self.main, self.exported = main, exported
        self.argv = argv
        self.reads, self.writes, self.patterns, self.mkdirs, self.listings = set(), {}, [], set(), []
        self.modules, self.syspath, self.write_templates, self.deleted = set(), set(), [], set()
        self.read_first, self.shell_cmds, self.globs_env = set(), [], {}
        self.funcs, self.active, self.guarded, self.loop_rows, self.in_class = {}, [], 0, 0, 0
        self.fallback, self.defaults, self.class_live, self.defined, self.no_confirm = set(), {}, [], set(), set()
        self._fn_cache, self._loop_cache = {}, {}      # structure of a function body / a loop body, computed once
        self.deftime = 0
        self.write_patterns, self.archives, self.uno = [], {}, {}   # extracted trees; open archives / documents
        self.ext_alias, self.used_ext, self.maybe_listings = {}, set(), []
        self.unresolved_listing, self.no_imports, self.forgotten = False, 0, set()
        try:
            tree = ast.parse(code)
        except (SyntaxError, ValueError, RecursionError, MemoryError, TypeError) as e:
            raise _Unparsable() from e
        counts, called = {}, set()
        for x in ast.walk(tree):
            if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Store):
                counts[x.id] = counts.get(x.id, 0) + 1
            elif isinstance(x, ast.Call):
                called.add(id(x.func))
        self.stable = {k for k, c in counts.items() if c == 1}     # names bound once: safe to read inside functions
        # functions used as values (callbacks for map / apply / threads / sorted keys): their effects are counted where
        # they are defined; a function only ever called by name is analysed at each call with its arguments
        self.value_refs = {x.id for x in ast.walk(tree) if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Load)
                           and id(x) not in called}
        self.chdir_funcs = {d.name for d in ast.walk(tree) if isinstance(d, (ast.FunctionDef, ast.AsyncFunctionDef))
                            and any(isinstance(c, ast.Call) and (_dotted(c.func) or "").split(".")[-1] == "chdir"
                                    for c in ast.walk(d))}
        self.toplevel = {d.name: d for d in tree.body if isinstance(d, (ast.FunctionDef, ast.AsyncFunctionDef))}
        self.mutated = set()        # names changed in place somewhere (x[k] = .., x.a = .., del x[k], x.append(..))
        for x in ast.walk(tree):
            tg = []
            if isinstance(x, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
                tg = x.targets if isinstance(x, ast.Assign) else [x.target]
            elif isinstance(x, ast.Delete):
                tg = x.targets
            elif isinstance(x, ast.Call) and isinstance(x.func, ast.Attribute) and x.func.attr in _MUTATORS:
                tg = [ast.Subscript(value=x.func.value, slice=ast.Constant(0))]
            for g in tg:
                if isinstance(g, (ast.Subscript, ast.Attribute)):
                    while isinstance(g, (ast.Subscript, ast.Attribute)):
                        g = g.value
                    if isinstance(g, ast.Name):
                        self.mutated.add(g.id)
        self.chdir_lines = [c.lineno for c in ast.walk(tree) if isinstance(c, ast.Call)
                            and (_dotted(c.func) or "").split(".")[-1] == "chdir" and hasattr(c, "lineno")]
        self.live = self._reachable(tree)
        self.block(tree.body)
        for p, kind in list(self.writes.items()):
            if kind == "full" and p in self.read_first:
                self.writes[p] = "edit"     # read-modify-write of one file: a patch, and the read is part of the patch
                self.reads.discard(p)

    def _reachable(self, tree):
        """names loaded by code that can run: module-level statements (class bodies included, function and method
        bodies not), plus - transitively - everything inside the top-level functions and classes those names, the
        functions used as values and (in an imported module) the names importers use refer to."""
        bodies = {d.name: d for d in tree.body if isinstance(d, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}

        def loads(nodes, skip_defs):
            out, stack = set(), list(nodes)
            while stack:
                x = stack.pop()
                if skip_defs and isinstance(x, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    stack.extend(getattr(x, "decorator_list", []))
                    stack.extend(list(x.args.defaults) + [d for d in x.args.kw_defaults if d is not None])
                    continue
                if skip_defs and isinstance(x, ast.If):
                    known = self.truth(x.test)
                    if known is not None:       # e.g. `if __name__ == "__main__":` of an imported module never runs
                        stack.append(x.test)
                        stack.extend(x.body if known else x.orelse)
                        continue
                if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Load):
                    out.add(x.id)
                stack.extend(ast.iter_child_nodes(x))
            return out
        live = loads(tree.body, True)
        seeds = set(live)
        if not self.main:
            seeds |= set(bodies) if self.exported is None else set(self.exported)
        done, frontier = set(), [n for n in seeds if n in bodies]
        while frontier:
            n = frontier.pop()
            if n in done:
                continue
            done.add(n)
            new = loads([bodies[n]], False)
            live |= new
            frontier.extend(m for m in new if m in bodies and m not in done)
        return live | done

    # -- values: every string the expression can take (all known), or None
    def vals(self, n, depth=0):
        if depth > 12 or n is None:
            return None
        if isinstance(n, ast.Constant):
            return [n.value] if isinstance(n.value, (str, int)) and not isinstance(n.value, bool) else None
        if isinstance(n, ast.Name):
            return self.env.get(n.id)
        if isinstance(n, ast.JoinedStr):
            acc = [""]
            for v in n.values:
                if isinstance(v, ast.Constant):
                    part = [str(v.value)]
                elif isinstance(v, ast.FormattedValue):
                    part = self.vals(v.value, depth + 1)
                    if part is None:
                        return None
                    if v.format_spec is not None:
                        spec = self.vals(v.format_spec, depth + 1)
                        if not spec or len(spec) != 1:
                            return None
                        try:
                            part = [format(x, spec[0]) for x in part]
                        except (ValueError, TypeError):
                            return None
                    part = [str(x) for x in part]
                else:
                    return None
                acc = [a + b for a in acc for b in part]
                if len(acc) > self.MAX_VALUES:
                    return None
            return acc
        if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Div, ast.Mod)):
            a, b = self.vals(n.left, depth + 1), self.vals(n.right, depth + 1)
            if a is None or b is None or len(a) * len(b) > self.MAX_VALUES:
                return None
            out = []
            for x in a:
                for y in b:
                    if isinstance(n.op, ast.Add):
                        if not (isinstance(x, str) and isinstance(y, str)):
                            return None
                        out.append(x + y)
                    elif isinstance(n.op, ast.Div):
                        if not (isinstance(x, str) and isinstance(y, str)):
                            return None         # 10 / 2 is a number, Path / int an error: not a path
                        out.append(posixpath.join(x, y))
                    else:
                        try:
                            out.append(str(x) % y)
                        except (TypeError, ValueError):
                            return None
            return out
        if isinstance(n, ast.IfExp):
            known = self.truth(n.test)
            return None if known is None else self.vals(n.body if known else n.orelse, depth + 1)
        if isinstance(n, ast.Subscript) and _dotted(n.value) == "sys.argv" and self.argv is not None:
            i = self.vals(n.slice, depth + 1)
            if i and len(i) == 1 and isinstance(i[0], int) and -len(self.argv) <= i[0] < len(self.argv):
                return [self.argv[i[0]]]
            return None
        if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name) and n.value.id in self.dicts:
            k = self.vals(n.slice, depth + 1)
            if k and len(k) == 1:
                hit = [v for kk, v in self.dicts[n.value.id] if kk == k[0]]
                return [hit[0]] if len(hit) == 1 and hit[0] is not None else None
            return None
        if isinstance(n, ast.Call):
            f = _dotted(n.func)
            if f in ("Path", "pathlib.Path", "PurePath", "PosixPath", "os.path.join", "posixpath.join") and n.args \
                    and not n.keywords:
                acc = [""]
                for a in n.args:
                    v = self.vals(a, depth + 1)
                    if v is None:
                        return None
                    acc = [posixpath.join(x, str(y)) if x else str(y) for x in acc for y in v]
                    if len(acc) > self.MAX_VALUES:
                        return None
                return acc
            if f in ("str", "os.fspath", "os.path.abspath", "os.path.expanduser", "os.path.normpath") and len(n.args) == 1:
                return self.vals(n.args[0], depth + 1)
            if (f or "").split(".")[-1] in ("systemPathToFileUrl", "pathname2url") and len(n.args) == 1:
                v = self.vals(n.args[0], depth + 1)
                return ["file://" + x for x in v if isinstance(x, str)] if v else None
            if isinstance(n.func, ast.Attribute) and n.func.attr == "joinpath" and not n.keywords:
                base = self.vals(n.func.value, depth + 1)
                parts = [self.vals(a, depth + 1) for a in n.args]
                if base is None or any(p is None or len(p) != 1 for p in parts) or len(base) > self.MAX_VALUES:
                    return None
                return [posixpath.join(str(b), *[str(p[0]) for p in parts]) for b in base]
            if isinstance(n.func, ast.Attribute) and n.func.attr == "format" and isinstance(n.func.value, ast.Constant) \
                    and isinstance(n.func.value.value, str) and not n.keywords:
                args = [self.vals(a, depth + 1) for a in n.args]
                if any(a is None or len(a) != 1 for a in args):
                    return None
                try:
                    return [n.func.value.value.format(*[a[0] for a in args])]
                except (IndexError, KeyError, ValueError, AttributeError, TypeError):
                    return None
        return None

    def strs(self, n):
        v = self.vals(n)
        return [x for x in v if isinstance(x, str)] if v else []

    def key(self, s):
        return _resolve(s, self.cwd)

    def literal_rows(self, it):
        """the rows of a loop iterable when they are all known: [value] for single targets, [tuple] for tuple targets."""
        if isinstance(it, ast.Name) and it.id in self.lists:
            return self.lists[it.id]
        if isinstance(it, (ast.List, ast.Tuple)):
            rows = []
            for e in it.elts:
                if isinstance(e, (ast.Tuple, ast.List)):
                    parts = [self.vals(x) for x in e.elts]
                    if any(p is None or len(p) != 1 for p in parts):
                        return None
                    rows.append(tuple(p[0] for p in parts))
                else:
                    v = self.vals(e)
                    if v is None or len(v) != 1:
                        return None
                    rows.append(v[0])
            return rows if len(rows) <= self.MAX_VALUES else None
        if isinstance(it, ast.Call):
            f = _dotted(it.func)
            if f == "range" and not it.keywords and 1 <= len(it.args) <= 3:
                nums = [self.vals(a) for a in it.args]
                if all(x is not None and len(x) == 1 and isinstance(x[0], int) for x in nums):
                    r = range(*[x[0] for x in nums])
                    return list(r) if len(r) <= self.MAX_VALUES else None
            if f in ("sorted", "list", "tuple", "reversed") and len(it.args) == 1:
                kws = {k.arg: k.value for k in it.keywords}
                rev = kws.pop("reverse", None) if f == "sorted" else None
                if kws or (rev is not None and not (isinstance(rev, ast.Constant) and isinstance(rev.value, bool))):
                    return None             # sorted(key=...): the order is not known
                inner = self.literal_rows(it.args[0])
                if inner is None:
                    return None
                if f == "sorted":
                    try:
                        return sorted(inner, reverse=bool(rev.value) if rev is not None else False)
                    except TypeError:
                        return None
                return list(reversed(inner)) if f == "reversed" else inner
            if isinstance(it.func, ast.Attribute) and isinstance(it.func.value, ast.Name) and it.func.value.id in self.dicts:
                items = self.dicts[it.func.value.id]
                if any(k is None or v is None for k, v in items):
                    return None
                if it.func.attr == "items":
                    return [(k, v) for k, v in items]
                if it.func.attr == "keys":
                    return [k for k, _ in items]
                if it.func.attr == "values":
                    return [v for _, v in items]
            if f == "enumerate" and 1 <= len(it.args) <= 2 and all(k.arg == "start" for k in it.keywords):
                start = it.args[1] if len(it.args) == 2 else (it.keywords[0].value if it.keywords else None)
                s0 = self.vals(start) if start is not None else [0]
                inner = self.literal_rows(it.args[0])
                if inner is None or not s0 or len(s0) != 1 or not isinstance(s0[0], int):
                    return None
                return [(i, v) for i, v in enumerate(inner, s0[0])]
            if f == "zip" and it.args:
                cols = [self.literal_rows(a) for a in it.args]
                if any(c is None for c in cols):
                    return None
                return list(zip(*cols))
        return None

    def bind(self, target, row):
        if isinstance(target, ast.Name):
            self.env[target.id] = [row] if not isinstance(row, tuple) else None
            self.lists.pop(target.id, None)
            self.dicts.pop(target.id, None)
            self.globs_env.pop(target.id, None)
            return True
        if isinstance(target, (ast.Tuple, ast.List)) and isinstance(row, tuple) and len(row) == len(target.elts):
            return all(self.bind(t, r) for t, r in zip(target.elts, row))
        self.unbind(target)
        return False

    def unbind(self, target):
        for n in ast.walk(target):
            if isinstance(n, ast.Name):
                self.env[n.id] = None
                self.lists.pop(n.id, None)
                self.dicts.pop(n.id, None)
                self.globs_env.pop(n.id, None)

    def forget(self, t):
        """a container changed in place (x[i] = ..., x.k = ..., del x[k]): what was known of it is no longer known."""
        while isinstance(t, (ast.Subscript, ast.Attribute, ast.Starred)):
            t = t.value
        if isinstance(t, ast.Name):
            self.forgotten.add(t.id)
            self.unbind(t)

    # -- statement lists: existence guards that skip the rest (`if exists(p): continue`) make later writes uncertain
    def block(self, stmts):
        extra = 0
        for i, st in enumerate(stmts):
            if isinstance(st, ast.If) and not st.orelse and st.body and isinstance(st.body[-1], ast.Continue) \
                    and not _guard_test(st.test):
                # a filter: `if <condition>: continue` - the rest of this row runs only when the condition is false
                self.visit(st.test)
                known = self.truth(st.test)
                if known is True:
                    self.block(st.body[:-1])
                    break
                if known is None:
                    self.branches([st.body[:-1], stmts[i + 1:]])
                    break
                continue
            self.visit(st)
            if isinstance(st, ast.If) and _guard_test(st.test) and _exits(st.body):
                extra += 1
                self.guarded += 1
            elif isinstance(st, (ast.If, ast.With)) and not (isinstance(st, ast.If) and _guard_test(st.test)):
                kind = self.continues(st)
                if kind == "always":
                    break               # the rest of this row never runs
                if kind == "maybe":
                    self.branches([[], stmts[i + 1:]])      # skipped on the rows where the continue happens
                    break
        self.guarded -= extra

    def continues(self, st):
        """'always' / 'maybe' / 'never': does statement st reach a continue of the enclosing loop (not inside a nested
        loop, function, or exception handler - a try body counts as run)."""
        if isinstance(st, ast.Continue):
            return "always"
        if isinstance(st, ast.If):
            known = self.truth(st.test)
            arms = [st.body if known else st.orelse] if known is not None else [st.body, st.orelse]
            kinds = [self.continues_list(a) for a in arms]
            if all(k == "always" for k in kinds) and kinds:
                return "always"
            return "maybe" if any(k != "never" for k in kinds) else "never"
        if isinstance(st, (ast.With, ast.AsyncWith)):
            return self.continues_list(st.body)
        if isinstance(st, ast.Try):
            return self.continues_list(st.body + st.orelse)
        return "never"

    def continues_list(self, stmts):
        for s in stmts:
            k = self.continues(s)
            if k != "never":
                return k
        return "never"

    _STATE = ("env", "lists", "dicts", "globs_env", "funcs")
    _SETS = ("reads", "modules", "syspath", "used_ext")
    _LISTS = ("shell_cmds", "patterns", "listings")

    def branches(self, bodies, keep_first=False, implicit_else=False, setups=None):
        """visit alternative statement lists from the same state. Names they bind differently (and the working
        directory, when it ends up different) become unknown. What only some alternatives do is not known to have
        happened: reads, imports, commands, glob reads and listings are kept when every alternative makes them, and a
        file only some alternatives write is an uncertain write. With keep_first the first alternative (a try body)
        counts as run and the others (its handlers) as maybe; with implicit_else the single body (a one-armed if) counts
        as run - the `if os.path.exists(p): load(p)` idiom - while the names it rebinds still become unknown."""
        start = {f: dict(getattr(self, f)) for f in self._STATE}
        start_cwd, outer_writes = self.cwd, self.writes
        start_defined, start_fallback, ends_defined = set(self.defined), set(self.fallback), []
        outer = {f: getattr(self, f) for f in self._SETS + self._LISTS}
        ends, effects = [], []
        for i, body in enumerate(bodies):
            for f in self._STATE:
                setattr(self, f, dict(start[f]))
            self.cwd = start_cwd
            for f in self._SETS:
                setattr(self, f, set())
            for f in self._LISTS:
                setattr(self, f, [])
            self.writes = dict(outer_writes)
            self.defined, self.fallback = set(start_defined), set(start_fallback)
            if setups:
                setups[i]()
            self.block(body)
            ends_defined.append((self.defined, self.fallback))
            ends.append(({f: getattr(self, f) for f in self._STATE}, self.cwd))
            eff = {f: getattr(self, f) for f in self._SETS + self._LISTS}
            eff["writes"] = {p: k for p, k in self.writes.items() if outer_writes.get(p) != k}
            effects.append(eff)
        for f, v in outer.items():
            setattr(self, f, v)
        self.writes = outer_writes
        if ends_defined:    # a definition analysed only on a path that may not run can be analysed again later
            if keep_first or implicit_else:
                self.defined, self.fallback = ends_defined[0]
            else:
                self.defined = start_defined | set.intersection(*[d for d, _ in ends_defined])
                self.fallback = start_fallback | set.intersection(*[f for _, f in ends_defined])
        if not effects:
            return
        if implicit_else:
            ends.append((start, start_cwd))
        if keep_first or implicit_else:
            sure, maybe = effects[0], effects[1:]
        else:
            sure = {f: set.intersection(*[set(e[f]) for e in effects]) for f in self._SETS}
            sure["shell_cmds"] = [c for c in effects[0]["shell_cmds"] if all(c in e["shell_cmds"] for e in effects)]
            sure["listings"] = [c for c in effects[0]["listings"] if all(c in e["listings"] for e in effects)]
            pats = [{rx.pattern for rx in e["patterns"]} for e in effects]
            sure["patterns"] = [rx for rx in effects[0]["patterns"] if all(rx.pattern in p for p in pats)]
            written = set().union(*[set(e["writes"]) for e in effects])
            sure["writes"] = {}
            for p in written:
                kinds = {e["writes"].get(p) for e in effects}
                sure["writes"][p] = kinds.pop() if len(kinds) == 1 and None not in kinds else "uncertain"
            maybe = []
        for f in self._SETS:
            getattr(self, f).update(sure[f])
        for f in self._LISTS:
            getattr(self, f).extend(sure[f])
        # a listing some alternative made did show its entries if it ran: not a reveal, but it was seen
        self.maybe_listings.extend(c for e in effects for c in e["listings"] if c not in sure["listings"])
        for p, kind in list(sure["writes"].items()) + [(p, "uncertain") for e in maybe for p in e["writes"]
                                                         if p not in sure["writes"]]:
            old = self.writes.get(p)
            if old == "full" or (old == "edit" and kind == "uncertain"):
                continue        # the code wrote the file for sure before: it is the writer whatever the branch did
            self.writes[p] = kind
        for f in self._STATE:
            merged = {}
            for name in set().union(*[set(e[f]) for e, _ in ends]):
                vs = [e[f].get(name, _MISSING) for e, _ in ends]
                same = all(v is vs[0] or (f in ("env", "lists", "dicts") and v == vs[0]) for v in vs)
                if same and vs[0] is not _MISSING:
                    merged[name] = vs[0]
                elif f in ("env", "funcs"):
                    merged[name] = None
            setattr(self, f, merged)
        cwds = {c for _, c in ends}
        self.cwd = cwds.pop() if len(cwds) == 1 else None

    def truth(self, n, depth=0):
        """True / False when a condition's value is known from the values in scope, else None."""
        if depth > 8 or n is None:
            return None
        if isinstance(n, ast.Constant):
            return bool(n.value) if isinstance(n.value, (bool, int, str, type(None))) else None
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.Not):
            t = self.truth(n.operand, depth + 1)
            return None if t is None else not t
        if isinstance(n, ast.BoolOp):
            ts = [self.truth(v, depth + 1) for v in n.values]
            if isinstance(n.op, ast.And):
                return False if False in ts else (True if all(t is True for t in ts) else None)
            return True if True in ts else (False if all(t is False for t in ts) else None)
        results = set()
        if isinstance(n, ast.Compare) and len(n.ops) == 1 and isinstance(n.ops[0], (ast.Eq, ast.NotEq, ast.In, ast.NotIn)):
            op, left, right = n.ops[0], self.vals(n.left, depth + 1), n.comparators[0]
            if left is None:
                return None
            if isinstance(op, (ast.In, ast.NotIn)) and isinstance(right, (ast.List, ast.Tuple, ast.Set)):
                parts = [self.vals(e, depth + 1) for e in right.elts]
                if any(p is None or len(p) != 1 for p in parts):
                    return None
                coll = [p[0] for p in parts]
                results = {x in coll for x in left}
            else:
                rv = self.vals(right, depth + 1)
                if rv is None:
                    return None
                for x in left:
                    for y in rv:
                        if isinstance(op, (ast.Eq, ast.NotEq)):
                            results.add(x == y)
                        elif isinstance(x, str) and isinstance(y, str):
                            results.add(x in y)
                        else:
                            return None
            if len(results) != 1:
                return None
            r = results.pop()
            return (not r) if isinstance(op, (ast.NotEq, ast.NotIn)) else r
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in ("startswith", "endswith") \
                and len(n.args) == 1 and not n.keywords:
            base = self.vals(n.func.value, depth + 1)
            a = n.args[0]
            if isinstance(a, ast.Tuple):
                parts = [self.vals(e, depth + 1) for e in a.elts]
                if any(p is None or len(p) != 1 for p in parts):
                    return None
                arg = tuple(p[0] for p in parts)
            else:
                v = self.vals(a, depth + 1)
                if v is None or len(v) != 1:
                    return None
                arg = v[0]
            if base is None or not all(isinstance(b, str) for b in base) or \
                    not all(isinstance(x, str) for x in (arg if isinstance(arg, tuple) else (arg,))):
                return None
            results = {getattr(b, n.func.attr)(arg) for b in base}
            return results.pop() if len(results) == 1 else None
        return None

    # -- bindings
    def visit_Assign(self, node):
        self.visit(node.value)
        v = self.vals(node.value)
        rows = self.literal_rows(node.value) if isinstance(node.value, (ast.List, ast.Tuple)) else None
        items = None
        if isinstance(node.value, ast.Dict) and len(node.value.keys) <= self.MAX_VALUES:
            items = []
            for k, val in zip(node.value.keys, node.value.values):
                kv, vv = (self.vals(k) if k is not None else None), self.vals(val)
                items.append((kv[0] if kv and len(kv) == 1 else None, vv[0] if vv and len(vv) == 1 else None))
        if isinstance(node.value, ast.Call) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            nm, fv = node.targets[0].id, _dotted(node.value.func) or ""
            if fv.split(".")[-1] in ("ZipFile", "open") and fv in ("zipfile.ZipFile", "ZipFile", "tarfile.open") and node.value.args:
                self.archives[nm] = node.value.args[0]
            elif isinstance(node.value.func, ast.Attribute) and node.value.func.attr == "loadComponentFromURL" and node.value.args:
                self.uno[nm] = [u for u in (self.file_url(x) for x in self.strs(node.value.args[0])) if u]
        if isinstance(node.value, ast.Name) and (node.value.id in self.lists or node.value.id in self.dicts
                                                 or node.value.id in self.globs_env):
            self.forget(node.value)     # q = files: a change through either name changes both; neither is known now
        for t in node.targets:
            if isinstance(t, ast.Name):
                self.env[t.id] = v
                self.lists.pop(t.id, None)
                self.dicts.pop(t.id, None)
                self.globs_env.pop(t.id, None)
                if rows is not None:
                    self.lists[t.id] = rows
                if items is not None:
                    self.dicts[t.id] = items
                if _is_glob_call(node.value):
                    self.globs_env[t.id] = node.value
            elif isinstance(t, (ast.Subscript, ast.Attribute)):
                self.forget(t)
            else:
                self.unbind(t)

    def visit_Delete(self, node):
        for t in node.targets:
            self.forget(t)

    def visit_AnnAssign(self, node):
        if node.value is not None:
            self.visit(node.value)
        if isinstance(node.target, ast.Name):
            self.env[node.target.id] = self.vals(node.value) if node.value is not None else None
            self.lists.pop(node.target.id, None)
            self.dicts.pop(node.target.id, None)
            self.globs_env.pop(node.target.id, None)
        else:
            self.forget(node.target)

    def visit_AugAssign(self, node):
        self.generic_visit(node)
        self.forget(node.target)

    def glob_keys(self, call):
        """the pattern strings of a glob call (glob.glob / Path(...).glob / rglob, also inside sorted / list)."""
        if isinstance(call, ast.Call) and _dotted(call.func) in ("sorted", "list") and call.args:
            call = call.args[0]
        if not isinstance(call, ast.Call) or not call.args:
            return []
        if _dotted(call.func) in _GLOB_FUNCS:
            return list(self.strs(call.args[0]))
        if isinstance(call.func, ast.Attribute) and call.func.attr in ("glob", "rglob"):
            return [posixpath.join(b, ("**/" if call.func.attr == "rglob" else "") + p)
                    for b in self.strs(call.func.value) for p in self.strs(call.args[0])]
        return []

    def confirm_glob(self, call):
        """a glob whose results reach a call that reads files: its pattern(s) count as reads."""
        for p in self.glob_keys(call):
            rx = _rooted_pattern(p, self.cwd)
            if rx:
                self.patterns.append(rx)

    def loop(self, target, it, bodies, ifs=(), confirm=True):
        """visit a loop / comprehension body once per known row (row-wise binding), else once with the targets unknown.
        A break / return in a loop body makes the rows alternatives (only what every row does is known to have
        happened); a comprehension filter is applied when its value is known, else the element's effects are
        conditional. A glob's matches count as read only when every row reads (no break, continue or filter)."""
        self.visit(it)
        glob_src = it if _is_glob_call(it) else (self.globs_env.get(it.id) if isinstance(it, ast.Name) else None)
        stmts = [s for b in bodies if isinstance(b, list) for s in b]
        exprs = [b for b in bodies if not isinstance(b, list)]
        names = _target_names(target)
        ck = (id(stmts[0]) if stmts else None, id(exprs[0]) if exprs else None, len(stmts), len(exprs), frozenset(names))
        shape = self._loop_cache.get(ck)
        if shape is None:          # (can stop early, reads every row, deletes every row, deletes every row by any path)
            as_stmts = stmts + [ast.Expr(value=e) for e in exprs]
            shape = self._loop_cache[ck] = (_stops(stmts), _every_row(as_stmts, _is_read_call, names),
                                            _every_row(as_stmts, _is_delete_call, names),
                                            _every_row(as_stmts, _is_delete_call))
        stops, reads_rows, deletes_rows, deletes_any = shape
        if glob_src is not None and not stops and not ifs:
            if confirm and reads_rows:
                self.confirm_glob(glob_src)
            if deletes_rows:
                self.deleted |= {k for k in (self.key(p) for p in self.glob_keys(glob_src)) if k}
        if isinstance(it, ast.Call) and not stops and not ifs and deletes_any and (
                _dotted(it.func) in ("os.listdir", "listdir", "os.scandir", "scandir") or
                (isinstance(it.func, ast.Attribute) and it.func.attr == "iterdir")):
            base = it.args[0] if _dotted(it.func) in ("os.listdir", "listdir", "os.scandir", "scandir") and it.args \
                else (it.func.value if isinstance(it.func, ast.Attribute) and it.func.attr == "iterdir" else None)
            for s in (self.strs(base) if base is not None else []):
                kd = self.key(s)
                if kd:
                    self.deleted.add(posixpath.join(kd, "*") if kd != "." else "*")   # every entry of the directory
        rows = self.literal_rows(it)
        if rows is not None and self.loop_rows + len(rows) <= 512:
            self.loop_rows += len(rows)
            if stops and len(rows) > 1:
                self.branches([stmts] * len(rows), setups=[(lambda r=r: self.bind(target, r)) for r in rows])
            else:
                for row in rows:
                    self.bind(target, row)
                    self.row(stmts + exprs, ifs)
        else:
            self.unbind(target)
            self.row(stmts + exprs, ifs)
        self.unbind(target)

    def row(self, body, ifs):
        for c in ifs:
            self.visit(c)
        known = [self.truth(c) for c in ifs]
        if False in known:
            return
        if None not in known:
            self.block(body)
        elif all(_guard_test(c) for c, t in zip(ifs, known) if t is None):
            self.guarded += 1
            self.branches([body], implicit_else=True)
            self.guarded -= 1
        else:
            self.branches([body, []])

    def visit_For(self, node):
        assigned = {x.id for st in node.body for x in ast.walk(st) if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Store)}
        for t in assigned:
            self.env[t] = None          # bound inside the loop: depends on the iteration
        self.loop(node.target, node.iter, [node.body])
        self.block(node.orelse)

    visit_AsyncFor = visit_For

    def visit_While(self, node):
        assigned = {x.id for x in ast.walk(node) if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Store)}
        for t in assigned:
            self.env[t] = None
        self.visit(node.test)
        self.block(node.body)
        self.block(node.orelse)

    def comprehension(self, node, elts):
        gens = node.generators
        if len(gens) == 1:
            g = gens[0]
            self.loop(g.target, g.iter, elts, ifs=list(g.ifs), confirm=id(node) not in self.no_confirm)
        else:
            for g in gens:
                self.visit(g.iter)
                self.unbind(g.target)
                for c in g.ifs:
                    self.visit(c)
            if any(g.ifs for g in gens):
                self.branches([list(elts), []])
            else:
                for e in elts:
                    self.visit(e)

    def visit_ListComp(self, node):
        self.comprehension(node, [node.elt])

    visit_SetComp = visit_GeneratorExp = visit_ListComp

    def visit_DictComp(self, node):
        self.comprehension(node, [node.key, node.value])

    def visit_If(self, node):
        self.visit(node.test)
        known = self.truth(node.test)
        if known is not None:
            self.block(node.body if known else node.orelse)
            return
        guard = _guard_test(node.test)
        self.guarded += guard
        if node.orelse:
            self.branches([node.body, node.orelse])
        else:
            self.branches([node.body], implicit_else=True)
        self.guarded -= guard

    def visit_IfExp(self, node):
        self.visit(node.test)
        known = self.truth(node.test)
        if known is not None:
            self.visit(node.body if known else node.orelse)
        else:
            self.branches([[ast.Expr(value=node.body)], [ast.Expr(value=node.orelse)]])

    def visit_Try(self, node):
        self.branches([node.body + node.orelse] + [h.body for h in node.handlers], keep_first=True)
        self.block(node.finalbody)

    visit_TryStar = visit_Try

    def visit_With(self, node):
        for item in node.items:
            self.visit(item.context_expr)
            if item.optional_vars is not None:
                self.unbind(item.optional_vars)
                c = item.context_expr
                if isinstance(item.optional_vars, ast.Name) and isinstance(c, ast.Call) and c.args and \
                        _dotted(c.func) in ("zipfile.ZipFile", "ZipFile", "tarfile.open"):
                    self.archives[item.optional_vars.id] = c.args[0]
        self.block(node.body)

    visit_AsyncWith = visit_With

    def visit_Import(self, node):
        if self.no_imports:
            return              # inside a method: whether it ever runs is not known
        for a in node.names:
            self.modules.add(a.name)
            if a.asname:
                self.ext_alias[a.asname] = a.name
            else:
                self.ext_alias[a.name.split(".")[0]] = a.name.split(".")[0]

    def visit_ImportFrom(self, node):
        if self.no_imports:
            return
        if node.module and not node.level:
            self.modules.add(node.module)
            for a in node.names:
                if a.name != "*":
                    self.modules.add(node.module + "." + a.name)
                    self.ext_alias[a.asname or a.name] = node.module + "." + a.name
                else:
                    self.used_ext.add(node.module + ".*")
        elif node.level:        # relative: resolved against the importing module's own package (modules_of)
            base = "." * node.level + (node.module or "")
            for a in node.names:
                if a.name != "*":
                    self.modules.add(base + ("." if node.module else "") + a.name)
                    self.ext_alias[a.asname or a.name] = base + ("." if node.module else "") + a.name
                else:
                    self.used_ext.add(base + ".*")
            if node.module:
                self.modules.add(base)

    def visit_Name(self, node):
        if isinstance(node.ctx, ast.Load) and node.id in self.ext_alias:
            self.used_ext.add(self.ext_alias[node.id])      # a name an import gave: the importer uses it

    def visit_Attribute(self, node):
        d = _dotted(node)
        if d and isinstance(node.ctx, ast.Load):
            root = d.split(".")[0]
            if root in self.ext_alias:
                self.used_ext.add(self.ext_alias[root] + d[len(root):])
        self.generic_visit(node)

    def exported_name(self, name):
        return not self.main and (self.exported is None or name in self.exported)

    def visit_ClassDef(self, node):
        # its body runs where it is defined; its methods only when called - counted where defined, arguments unknown,
        # for a class that code which can run refers to (or an imported module's class an importer uses)
        live = node.name in self.live or self.exported_name(node.name)
        self.in_class += 1
        self.class_live.append(live)
        try:
            self.generic_visit(node)
        finally:
            self.in_class -= 1
            self.class_live.pop()

    def visit_FunctionDef(self, node):
        if self.in_class:
            if self.class_live and self.class_live[-1]:
                self.define_time(node, imports=False)   # a method: imports in it are not counted (lazy imports)
            return
        a = node.args
        self.defaults[node.name] = ([self.vals(d) for d in a.defaults],
                                    [self.vals(d) if d is not None else _MISSING for d in a.kw_defaults])
        self.funcs[node.name] = node        # analysed at each call by name (call_user)
        if (node.name in self.value_refs and node.name in self.live) or self.exported_name(node.name):
            # a function passed as a value (map / apply / a thread / a sort key) or used by an importer: where and with
            # what it runs is not followed - its effects are counted here, in the branch it is defined in, arguments
            # unknown
            self.define_time(node, imports=True)

    visit_AsyncFunctionDef = visit_FunctionDef

    def _stale_after(self, fn, bound, changed, call=None, params=()):
        """after a function body: the globals it declares and the outer containers it changed in place (also through a
        parameter the caller passed a name to) are no longer known."""
        info = self._fn_cache.get(id(fn))
        if info is None:
            info = self._fn_cache[id(fn)] = (
                {n for st in ast.walk(fn) if isinstance(st, (ast.Global, ast.Nonlocal)) for n in st.names},
                {x.id for x in ast.walk(fn) if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Store)})
        declared = info[0]
        local = (set(bound) | info[1]) - declared
        stale = declared | (changed - local)
        if call is not None:
            stale |= {x.id for p, x in zip(params, call.args) if isinstance(x, ast.Name) and p in changed}
            stale |= {k.value.id for k in call.keywords if k.arg in changed and isinstance(k.value, ast.Name)}
        for name in stale:
            self.env[name] = None
            self.lists.pop(name, None)
            self.dicts.pop(name, None)
            self.globs_env.pop(name, None)
        return stale

    def define_time(self, node, imports=True):
        if id(node) in self.defined:
            return                  # analysed once (a def in a loop, or in a function expanded at several calls)
        self.defined.add(id(node))
        outer_forgotten, self.forgotten = self.forgotten, set()
        saved = (dict(self.env), self.cwd, dict(self.lists), dict(self.dicts), dict(self.globs_env))
        keep = self.stable - self.mutated          # values that cannot have changed before the function runs
        self.env = {k: v for k, v in self.env.items() if k in keep}
        self.lists = {k: v for k, v in self.lists.items() if k in keep}
        self.dicts = {k: v for k, v in self.dicts.items() if k in keep}
        if any(ln > getattr(node, "end_lineno", 10 ** 9) for ln in self.chdir_lines):
            self.cwd = None             # the code changes directory after defining it: where it runs is not known
        a = node.args
        for p in a.args + a.kwonlyargs + a.posonlyargs + [x for x in (a.vararg, a.kwarg) if x is not None]:
            self.env[p.arg] = None
        self.active.append(node.name)
        self.no_imports += not imports
        self.deftime += 1
        try:
            self.block(node.body)
        finally:
            self.deftime -= 1
            self.no_imports -= not imports
            self.active.pop()
            self.env, self.cwd, self.lists, self.dicts, self.globs_env = saved
            changed = self.forgotten
            bound = {x.arg for x in a.args + a.kwonlyargs + a.posonlyargs + [y for y in (a.vararg, a.kwarg) if y]}
            self.forgotten = outer_forgotten | changed | self._stale_after(node, bound, changed)

    def visit_Lambda(self, node):
        saved = dict(self.env)
        for a in node.args.args:
            self.env[a.arg] = None
        self.visit(node.body)
        self.env = saved

    # -- effects
    def write_key(self, k, kind="full"):
        if self.guarded:
            kind = "uncertain"
        if k and (self.writes.get(k) != "full" or kind == "uncertain"):
            self.writes[k] = kind

    def extracted(self, dest_node):
        """an archive extracted into a directory: every file under it is written (a pattern)."""
        for d in (self.strs(dest_node) if dest_node is not None else []):
            k = self.key(d)
            if k and k not in (".", WS):
                self.write_patterns.append((posixpath.join(k, "**"), "uncertain" if self.guarded else "full"))

    @staticmethod
    def file_url(s):
        return s[7:] if isinstance(s, str) and s.startswith("file://") else None

    def write(self, n, kind="full"):
        if self.guarded:
            kind = "uncertain"           # e.g. `if not os.path.exists(p): np.save(p, ...)`: may not have run
        values = self.strs(n)
        for s in values:
            k = self.key(s)
            if k and (self.writes.get(k) != "full" or kind == "uncertain"):
                self.writes[k] = kind
        if not values and isinstance(n, ast.JoinedStr):
            tmpl = "".join(str(v.value) if isinstance(v, ast.Constant) else "*" for v in n.values)
            if "/" in tmpl.strip("*"):
                k = self.key(tmpl)
                if k:
                    self.write_templates.append(k)

    def read(self, n):
        if isinstance(n, (ast.List, ast.Tuple, ast.Set)):
            for e in n.elts:
                self.read(e)
            return
        for s in self.strs(n):
            if _pathlike(s):
                k = self.key(s)
                if k:
                    self.reads.add(k)
                    if k not in self.writes and not self.deftime:
                        self.read_first.add(k)     # (a method / callback runs later: not a read before this code's writes)

    def visit_Call(self, node):
        f = _dotted(node.func)
        if f in ("next", "any", "all", "islice", "itertools.islice") and node.args \
                and isinstance(node.args[0], ast.GeneratorExp):
            self.no_confirm.add(id(node.args[0]))   # next(... for f in glob) reads one file; any / all may stop early
        attr = node.func.attr if isinstance(node.func, ast.Attribute) else None
        kw = {k.arg: k.value for k in node.keywords if k.arg}
        args = list(node.args)
        skip = set()            # argument nodes whose strings are not reads
        if f in ("os.chdir", "chdir"):
            target = self.strs(args[0]) if args else []
            self.cwd = _abs_dir(_resolve(target[0], self.cwd)) if len(target) == 1 and _resolve(target[0], self.cwd) else None
            return
        if f in ("open", "io.open", "codecs.open") and args:
            mode = args[1] if len(args) > 1 else kw.get("mode")
            m = (self.strs(mode) or ["r"])[0] if mode is not None else "r"
            if re.search(r"[wx]", m):
                self.write(args[0])
                skip.add(id(args[0]))
            elif "a" in m or "+" in m:
                self.write(args[0], "edit")
                skip.add(id(args[0]))
        elif f in _MODE_OPENERS and args:
            mode = args[1] if len(args) > 1 else kw.get("mode")
            m = (self.strs(mode) or ["r"])[0] if mode is not None else "r"
            if re.search(r"[wx]", m):
                self.write(args[0])
                skip.add(id(args[0]))
            elif "a" in m or "+" in m:
                self.write(args[0], "edit")
                skip.add(id(args[0]))
        elif attr in ("write_text", "write_bytes"):
            self.write(node.func.value)
            skip.add(id(node.func.value))
        elif attr == "open" and isinstance(node.func, ast.Attribute) and f not in _READ_FUNCS:
            m = (self.strs(args[0]) or ["r"])[0] if args else ((self.strs(kw.get("mode")) or ["r"])[0] if kw.get("mode") else "r")
            if re.search(r"[wx]", m):
                self.write(node.func.value)
                skip.add(id(node.func.value))
            elif "a" in m or "+" in m:
                self.write(node.func.value, "edit")
                skip.add(id(node.func.value))
        elif attr in ("unlink", "rmdir") and isinstance(node.func, ast.Attribute):
            skip.add(id(node.func.value))
            self.deleted |= {k for k in (self.key(s) for s in self.strs(node.func.value)) if k}
        elif attr == "mkdir" and isinstance(node.func, ast.Attribute) and f != "os.mkdir":
            self.mkdirs |= {k for k in (self.key(s) for s in self.strs(node.func.value)) if k}
            skip.add(id(node.func.value))
        elif attr in ("glob", "rglob", "iterdir") and isinstance(node.func, ast.Attribute) and f not in _GLOB_FUNCS:
            skip.add(id(node.func.value))
            for b in self.strs(node.func.value):
                kb = self.key(b)
                if kb:
                    pats = self.strs(args[0]) if args and attr != "iterdir" else [""]
                    self.listings.append((kb, attr == "rglob" or any("**" in p for p in pats)))
            skip |= {id(a) for a in args}
        if (f in _GLOB_FUNCS or f in _LIST_FUNCS) and args and not self.strs(args[0]):
            self.unresolved_listing = True      # a listing of a directory that is not known
        if attr in ("glob", "rglob", "iterdir") and isinstance(node.func, ast.Attribute) and f not in _GLOB_FUNCS \
                and not self.strs(node.func.value):
            self.unresolved_listing = True
        if f in _GLOB_FUNCS and args:
            skip.add(id(args[0]))
            for p in self.strs(args[0]):
                kd = self.key(_static_dir(p))
                if kd:
                    self.listings.append((kd, "**" in p))
        elif f in _LIST_FUNCS:
            for t in (self.strs(args[0]) if args else ["."]):
                kt = self.key(t)
                if kt:
                    self.listings.append((kt, _LIST_FUNCS[f]))
            skip |= {id(a) for a in args}
        elif f in _DELETE:
            for a in args:
                skip.add(id(a))
                self.deleted |= {k for k in (self.key(s) for s in self.strs(a)) if k}
        elif f in _MKDIR or f == "os.mkdir":
            for a in args[:1]:
                skip.add(id(a))
                self.mkdirs |= {k for k in (self.key(s) for s in self.strs(a)) if k}
        elif f in ("shutil.unpack_archive", "unpack_archive") and args:
            self.read(args[0])
            self.extracted(args[1] if len(args) > 1 else kw.get("extract_dir"))
            skip |= {id(a) for a in args[1:]}
        elif attr == "extractall" and isinstance(node.func, ast.Attribute):
            src = node.func.value
            if isinstance(src, ast.Name) and src.id in self.archives:
                self.read(self.archives[src.id])
            self.extracted(args[0] if args else kw.get("path"))
            skip |= {id(a) for a in args}
        elif attr == "extract" and isinstance(node.func, ast.Attribute) and len(args) >= 1:
            dest = args[1] if len(args) > 1 else kw.get("path")
            for m_ in self.strs(args[0]):
                for d in (self.strs(dest) if dest is not None else ["."]):
                    self.write_key(self.key(posixpath.join(d, m_)))
            skip |= {id(a) for a in args}
        elif attr == "loadComponentFromURL" and args:
            for u in (self.file_url(x) for x in self.strs(args[0])):
                if u and self.key(u):
                    self.reads.add(self.key(u))
            skip |= {id(a) for a in args}
        elif attr == "store" and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) \
                and node.func.value.id in self.uno:
            for u in self.uno[node.func.value.id]:
                self.write_key(self.key(u), "edit")     # a LibreOffice document saved in place
        elif attr in ("storeToURL", "storeAsURL") and args:
            for u in (self.file_url(x) for x in self.strs(args[0])):
                self.write_key(self.key(u) if u else None)
            skip |= {id(a) for a in args}
        elif f in ("runpy.run_path", "run_path") and args:
            self.shell_cmds += [("python3 " + shlex.quote(s), self.cwd) for s in self.strs(args[0])]   # runs the script
        elif f == "exec" and args and isinstance(args[0], ast.Call) and isinstance(args[0].func, ast.Attribute) \
                and args[0].func.attr == "read" and isinstance(args[0].func.value, ast.Call) \
                and _dotted(args[0].func.value.func) == "open" and args[0].func.value.args:
            self.shell_cmds += [("python3 " + shlex.quote(s), self.cwd) for s in self.strs(args[0].func.value.args[0])]
        elif f in ("sys.path.insert", "sys.path.append"):
            for a in args[-1:]:
                skip.add(id(a))
                self.syspath |= {_abs_dir(k) for k in (self.key(s) for s in self.strs(a)) if k}
        elif f in _SUBPROCESS and args:
            self.subprocess(args[0], kw)
            skip.add(id(args[0]))
        if f in _NONREAD_FUNCS or (attr in _NONREAD_ATTRS and f not in _READ_FUNCS):
            skip |= {id(a) for a in args} | {id(v) for v in kw.values()}
        if attr in _WRITE_METHODS and (args or kw) and f not in _WRITE_FUNCS_ARG0 and f not in _WRITE_FUNCS_ARG1:
            target = args[0] if args else (kw.get("path") or kw.get("fname") or kw.get("filename")
                                           or kw.get("path_or_buf") or kw.get("excel_writer"))
            if target is not None:
                self.write(target)
                skip.add(id(target))
        if f in _WRITE_FUNCS_ARG0 and (args or kw.get("file") or kw.get("fname") or kw.get("path")):
            target = args[0] if args else kw.get("file") or kw.get("fname") or kw.get("path")
            self.write(target)
            skip.add(id(target))
        elif f in _WRITE_FUNCS_ARG1 and len(args) > 1:
            self.write(args[1])
            skip.add(id(args[1]))
        if attr in _MUTATORS and isinstance(node.func, ast.Attribute):
            root = node.func.value
            while isinstance(root, (ast.Subscript, ast.Attribute)):
                root = root.value
            if isinstance(root, ast.Name):
                self.forgotten.add(root.id)     # changed in place (a caller's container passed in, too)
                if root.id in self.lists or root.id in self.dicts or root.id in self.globs_env:
                    self.forget(root)           # a known list / dict / glob result changed in place
            if attr in ("pop", "remove", "setdefault", "discard"):
                skip |= {id(a) for a in args}
        expanded = self.call_user(node)
        if _is_read_call(node):
            for a in args + list(kw.values()):
                for x in _flows(a):
                    if _is_glob_call(x):
                        self.confirm_glob(x)
                    elif isinstance(x, ast.Name) and x.id in self.globs_env:
                        self.confirm_glob(self.globs_env[x.id])
        if not expanded:
            for a in args + list(kw.values()):
                if id(a) not in skip:
                    self.read(a)
        if isinstance(node.func, ast.Attribute) and id(node.func.value) not in skip and attr not in _NONREAD_ATTRS:
            self.read(node.func.value)
        self.generic_visit(node)
        if not expanded and self.chdir_funcs and any(
                (isinstance(x, ast.Name) and x.id in self.chdir_funcs) or
                (isinstance(x, ast.Attribute) and x.attr in self.chdir_funcs) for x in ast.walk(node)):
            self.cwd = None         # a function that changes directory may have run here: the directory is unknown

    def subprocess(self, cmd, kw):
        cwd = self.cwd
        if "cwd" in kw:
            c = self.strs(kw["cwd"])
            r = _resolve(c[0], self.cwd) if len(c) == 1 else None
            if r is None:
                return
            cwd = _abs_dir(r)
        if cwd is None:
            return
        if isinstance(cmd, (ast.List, ast.Tuple)) and cmd.elts:
            words = []
            for i, e in enumerate(cmd.elts):
                if isinstance(e, ast.Attribute) and _dotted(e) == "sys.executable":
                    words.append("python3")
                    continue
                v = self.strs(e)
                if len(v) == 1:
                    words.append(v[0])
                elif i == 0:
                    return
                else:
                    words.append("__ARG__")
            self.shell_cmds.append((" ".join(shlex.quote(w) for w in words), cwd))
        else:
            self.shell_cmds += [(c, cwd) for c in self.strs(cmd)]

    def call_user(self, node):
        """analyse a function defined in this code at a call by name, with the call's arguments (up to 3 levels deep;
        deeper, it is analysed once with its arguments unknown)."""
        fn = self.funcs.get(node.func.id) if isinstance(node.func, ast.Name) else None
        if fn is None and self.active and isinstance(node.func, ast.Name) and node.func.id not in self.funcs:
            fn = self.toplevel.get(node.func.id)    # inside a function body: a top-level function defined further down
        if fn is None or fn.name in self.active:
            return False
        if len(self.active) >= 3:
            if fn.name not in self.fallback:
                self.fallback.add(fn.name)
                self.define_time(fn)
            return False
        a = fn.args
        params = [x.arg for x in a.posonlyargs + a.args]
        bound = {p: None for p in params + [x.arg for x in a.kwonlyargs] + [x.arg for x in (a.vararg, a.kwarg) if x]}
        dflt, kwdflt = self.defaults.get(fn.name, ([None] * len(a.defaults), [None] * len(a.kw_defaults)))
        for p, d in zip(params[len(params) - len(a.defaults):], dflt):   # evaluated where the function was defined
            bound[p] = d
        for x, d in zip(a.kwonlyargs, kwdflt):
            if d is not _MISSING:
                bound[x.arg] = d
        if any(isinstance(x, ast.Starred) for x in node.args) or any(k.arg is None for k in node.keywords):
            bound = {p: None for p in bound}         # *args / **kwargs at the call: which parameter gets what is not known
        else:
            for p, x in zip(params, node.args):
                bound[p] = self.vals(x)
            for k in node.keywords:
                if k.arg in bound:
                    bound[k.arg] = self.vals(k.value)
        saved = (dict(self.env), dict(self.lists), dict(self.dicts), dict(self.globs_env))
        outer_forgotten, self.forgotten = self.forgotten, set()
        self.env.update(bound)
        for p in bound:
            self.lists.pop(p, None)
            self.dicts.pop(p, None)
            self.globs_env.pop(p, None)
        self.active.append(fn.name)
        try:
            self.block(fn.body)
        finally:
            self.active.pop()
            # its local names go away; an os.chdir it made stays in effect (the working directory is per process)
            self.env, self.lists, self.dicts, self.globs_env = saved
            changed = self.forgotten
            self.forgotten = outer_forgotten | changed | self._stale_after(fn, bound, changed, node, params)
        return True


def _python(code, cwd, script_dir=None, argv=None, main=True, exported=None):
    """None when the code does not parse (it never ran). An error of the analysis itself propagates, so the caller can
    make the step's writes uncertain instead of silently dropping them."""
    try:
        return _Py(code, cwd, script_dir, argv, main, exported)
    except _Unparsable:
        return None


# ------------------------------------------------------------------------------------------------ shell
def _segments(text):
    return [s.strip() for s in _SPLIT.split(text)][:400]


def _cd(target, cwd):
    """the working directory after `cd target`; None when it is not known ($VAR, ~, -, no target, or a relative
    target from an unknown directory)."""
    if not target or target == "-" or target.startswith("~") or "$" in target or "`" in target:
        return None
    r = _resolve(target, cwd)
    return _abs_dir(r) if r else None


_KW_LEAD = re.compile(r"^(?:(?:then|else|elif|do|\{|!)\s+)+")
_REDIR_TAIL = re.compile(r"(?:\s*\d*(?:>>|>&|&>|>|<)\s*[^\s()<>&]+)+\s*")
_BLOCK_OPEN = ("if", "case", "for", "while", "until", "select")
_BLOCK_CLOSE = ("fi", "esac", "done")
_SPLIT_KEEP = re.compile("(" + _SPLIT.pattern + ")")


def _seg_walk(text):
    """[(command, conditional, opens, closes)] for the commands of a shell text. conditional: it runs on some paths only
    (after ||, after a test joined with &&, inside then / else / do); opens / closes: subshell parentheses it starts /
    ends (a cd inside ( ... ) does not outlive it)."""
    parts = _SPLIT_KEEP.split(text)
    out, prev_head, sep, depth = [], "", "", 0
    for i in range(0, min(len(parts), 801), 2):
        seg = parts[i].strip()
        nxt = parts[i + 1] if i + 1 < len(parts) else ""
        if not seg and sep.strip() in ("&&", "||") and nxt.strip() in ("", "\n"):
            continue            # a line continued after && / ||: the next command keeps that separator
        cond = depth > 0 or sep.strip() == "||" or (sep.strip() == "&&" and prev_head in ("test", "[", "[["))
        word = seg.split()[0].rstrip(");") if seg.split() else ""
        if word in _BLOCK_OPEN:
            depth += 1          # the body of an if / case / loop runs on some paths only (its condition always runs)
        elif word in _BLOCK_CLOSE:
            depth = max(0, depth - 1)
        m = _KW_LEAD.match(seg)
        if m:
            cond, seg = True, seg[m.end():]
        opens = len(seg) - len(seg.lstrip("("))
        seg = seg.lstrip("(").strip()
        tail = ""
        rp = seg.rfind(")")
        if rp >= 0 and seg[rp + 1:].strip() and _REDIR_TAIL.fullmatch(seg[rp + 1:]):
            tail, seg = seg[rp + 1:].strip(), seg[:rp + 1]
        bal = seg.count(")") - seg.count("(")
        closes = 0
        while bal > 0 and seg.endswith(")"):
            seg, closes, bal = seg[:-1].rstrip(), closes + 1, bal - 1
        if tail and not closes:
            seg, tail = (seg + " " + tail).strip(), ""    # $( ... ) > f, \( ... \) > f: the command's own redirect
        if seg:
            out.append((seg, cond, opens, closes))
            prev_head = seg.split()[0] if seg.split() else ""
        elif opens or closes:
            out.append(("", cond, opens, closes))
        if tail:
            out.append(("true " + tail, cond, 0, 0))   # ( ... ) > f: written after the subshell, from the outer directory
        sep = nxt
    return out


def _cd_of(seg, cur):
    """the working directory after a cd / pushd / popd command `seg`; None when not known."""
    m = re.match(r"(cd|pushd|popd)(?=\s|$)(.*)$", seg, re.S)
    if not m:
        return cur
    if m.group(1) == "popd":
        return None
    try:
        words = [w for w in shlex.split(m.group(2)) if not w.startswith("-")]
    except ValueError:
        return None
    return _cd(words[0] if words else None, cur)


def _lead_cwd(prefix, cwd):
    """the working directory after the cd / pushd / popd's in `prefix` (the part of a command before some point;
    heredoc / python -c bodies are not shell). Inside a subshell that is still open, a cd there is not known to last."""
    cur, stack = cwd, []
    for seg, cond, opens, closes in _seg_walk(_strip_bodies(prefix) if ("<<" in prefix or "-c" in prefix) else prefix):
        stack += [cur] * opens
        if re.match(r"(?:cd|pushd|popd)(?=\s|$)", seg):
            cur = None if cond else _cd_of(seg, cur)
        for _ in range(closes):
            cur = stack.pop() if stack else cur    # a ) with no ( before it closes a $( ... ), not a subshell
    return cur


def _heredoc_files(cmd, cwd, appends=None):
    """{path: body} for `cat > f <<EOF ... EOF`, `cat <<EOF > f`, `tee f <<EOF` in a shell command; paths written with
    >> / tee -a are also added to `appends` (a set) when given."""
    out = {}
    for m in _HEREDOC_ANY.finditer(cmd[:400_000]):
        line_start = cmd.rfind("\n", 0, m.start()) + 1
        head = cmd[line_start:m.start()] + " " + m.group(2)
        if re.search(r"python[\d.]*[ \t]+(?:-[ \t]*)?$", cmd[line_start:m.start()]):
            continue
        r = re.search(r"(?<![<>0-9&])(>>?)\s*([^\s;&|<>()]+)", head)
        t = re.search(r"(?:^|[\s;&|])tee(\s+-a)?\s+([^\s;&|<>()]+)", head)
        target = r.group(2) if r else (t.group(2) if t else None)
        if target and re.search(r"(?:^|[\s;&|])(?:cat|tee)\b", head):
            path = _resolve(target.strip("'\""), _lead_cwd(cmd[:m.start()], cwd))
            if not path:
                continue        # a relative file from an unknown working directory
            out[path] = m.group(3)
            if appends is not None and ((r and r.group(1) == ">>") or (not r and t and t.group(1))):
                appends.add(path)
    return out


def _strip_bodies(cmd):
    flat = _HEREDOC_ANY.sub(lambda m: "<<" + m.group(1) + m.group(2), cmd)
    flat = _PYC.sub("python3 -c ''", flat)
    return re.sub(r"(?:^|(?<=\s))#[^\n]*", "", flat)


class _Sh:
    """Reads, writes, listings and deletions of one shell command (python heredoc / -c bodies go to _Py)."""

    def __init__(self, cmd, cwd, failed, script_of, depth=0):
        self.reads, self.writes, self.patterns, self.mkdirs, self.listings = set(), {}, [], set(), []
        self.modules, self.write_templates, self.deleted, self.runs = set(), [], set(), []
        self.ext_uses, self.maybe_listings, self.unresolved_listing = set(), [], False
        self.unanalysed = []        # code whose analysis failed: the run-written files it names become uncertain
        self.write_patterns = []    # (pattern, kind): trees an archive was extracted into
        self.failed, self.script_of, self.depth = failed, script_of, depth
        cmd = cmd[:400_000]
        self.appends = set()
        self.local = _heredoc_files(cmd, cwd, self.appends) if "<<" in cmd else {}
        for path in self.local:
            # the heredoc is written before anything after it in the command can fail
            self.writes[path] = "edit" if path in self.appends else "full"
        if "<<" in cmd:
            for m in _HEREDOC_PY.finditer(cmd):
                self.python(m.group(2), _lead_cwd(cmd[:m.start()], cwd))
        if "-c" in cmd:
            for m in _PYC.finditer(cmd):
                body = m.group(1)[1:-1]
                self.python(body.replace('\\"', '"') if m.group(1).startswith('"') else body, _lead_cwd(cmd[:m.start()], cwd))
        flat = _strip_bodies(cmd) if ("<<" in cmd or "-c" in cmd or "#" in cmd) else cmd
        if "xargs" in flat:
            self.xargs_deletes(flat, cwd)
        if "for " in flat and " do" in flat:
            self.for_loops(flat, cwd)
        cur, stack = cwd, []
        for seg, cond, opens, closes in _seg_walk(flat):
            stack += [cur] * opens
            if seg:
                try:
                    new = self.segment(seg, cur)
                except (ValueError, TypeError, re.error, RecursionError):
                    new = cur
                cur = None if cond and re.match(r"(?:cd|pushd|popd)(?=\s|$)", seg) else new
            for _ in range(closes):
                cur = stack.pop() if stack else cur

    def xargs_deletes(self, flat, cwd):
        """`ls <args> | xargs rm`, `find <dirs> [-name x] | xargs rm`: what the listing names is deleted."""
        for m in re.finditer(r"(?:^|[;&|\n(])\s*(ls|find)\b([^|;&\n]*)\|\s*xargs\b[^|;&\n]*?\b(?:rm|unlink)\b", flat):
            here = _lead_cwd(flat[:m.start()], cwd)      # after the cd's before it
            try:
                words = shlex.split(m.group(2))
            except ValueError:
                continue
            if here is None:
                continue
            if m.group(1) == "ls":
                for w in words:
                    if not w.startswith("-") and "$" not in w and _resolve(w, here):
                        self.deleted.add(_resolve(w, here))
            else:
                self.find_deletes(words, here)

    def find_deletes(self, rest, cwd):
        stop = next((i for i, w in enumerate(rest) if w.startswith(("-", "!", "("))), len(rest))
        names = [rest[i + 1] for i, w in enumerate(rest[:-1]) if w in ("-name", "-iname")]
        for r in (rest[:stop] or ["."]):
            kr = _resolve(r, cwd) if "$" not in r else None
            if not kr:
                continue
            if names:
                self.deleted |= {posixpath.join(kr, "**", nm) if kr != "." else "**/" + nm for nm in names if "/" not in nm}
            else:
                self.deleted.add(kr)

    def put(self, path, kind):
        if path and not path.startswith("/dev/") and self.writes.get(path) != "full":
            self.writes[path] = "uncertain" if self.failed else kind

    def put_tree(self, d, cwd):
        k = _resolve(d, cwd) if d and "$" not in d else None
        if k and k not in (".", WS) and not k.startswith("/dev"):
            self.write_patterns.append((posixpath.join(k, "**"), "uncertain" if self.failed else "full"))

    def for_loops(self, flat, cwd):
        """`for f in <files>; do ... "$f" ...; done`: when the body hands the variable to a command that reads (or
        deletes) it, every file of the list is read (deleted)."""
        for m in re.finditer(r"(?:^|[;&|\n(])\s*for\s+([A-Za-z_]\w*)\s+in\s+([^;\n]*?)\s*(?:;|\n)\s*do\b(.*?)(?:;|\n)\s*done\b",
                             flat[:200_000], re.S):
            var, items, body = m.group(1), m.group(2), m.group(3)
            if "$(" in items or "`" in items:
                continue
            use = self.loop_use(body, var)
            if not use:
                continue
            here = _lead_cwd(flat[:m.start()], cwd)
            try:
                words = shlex.split(items)
            except ValueError:
                continue
            for w in words:
                if "$" in w:
                    continue
                if use == "read":
                    self.read_token(w, here)
                elif _resolve(w, here):
                    self.deleted.add(_resolve(w, here))

    @staticmethod
    def loop_use(body, var):
        ref = re.compile(r"\$\{?" + re.escape(var) + r"(?![A-Za-z0-9_])")
        for seg, _c, _o, _cl in _seg_walk(body):
            if not ref.search(seg):
                continue
            try:
                toks = shlex.split(seg)
            except ValueError:
                continue
            while toks and (toks[0] in _SH_KEYWORDS or re.fullmatch(r"[A-Za-z_]\w*=.*", toks[0]) or toks[0] in _SH_PREFIX):
                toks = toks[1:]
            if not toks:
                continue
            head = posixpath.basename(toks[0])
            args_, skip_next = [], False
            for w in toks[1:]:
                if skip_next:
                    skip_next = False
                    continue
                if w in (">", ">>", "2>", "&>", "<"):
                    skip_next = w != "<"
                    if w == "<":
                        args_.append("<")
                    continue
                if re.match(r"\d*>", w):
                    continue        # an output redirect target is not a read
                args_.append(w)
            if not any(ref.search(w) for w in args_):
                continue
            if head in _SH_DELETE:
                return "delete"
            if head in _SH_SILENT or head in _SH_LISTING or head in ("mkdir", "cd", "pushd", "popd", "touch"):
                continue
            return "read"
        return None

    def script_text(self, k):
        if k in self.local:
            if k in self.appends:
                base = self.script_of(k)
                return None if base is None else base + "\n" + self.local[k]
            return self.local[k]
        return self.script_of(k)

    def python(self, code, cwd, script=None, script_dir=None, argv=None, package=None):
        try:
            py = _python(code, cwd, script_dir, argv)
        except (Exception, RecursionError):  # noqa: BLE001 - the analysis failed, not the code
            self.unanalysed.append(code)
            if script:
                self.runs.append((script, None))
            return
        if py is None:
            if script:
                self.runs.append((script, None))
            return
        self.reads |= py.reads
        self.patterns += py.patterns
        self.mkdirs |= py.mkdirs
        self.listings += py.listings
        self.write_patterns += [(pt, "uncertain" if self.failed else kd) for pt, kd in py.write_patterns]
        self.maybe_listings += py.maybe_listings
        self.unresolved_listing |= py.unresolved_listing
        # import search path: a script run by file name gets its own directory, code given inline (-c, a heredoc, the
        # python tool) the working directory; plus sys.path entries the code adds
        dirs = {d for d in ({script_dir} if script is not None else {cwd}) | py.syspath if d}
        group = frozenset(dirs)     # one process's search path: a name found in two of its directories is ambiguous
        def absolute(m):        # a relative import of a module run with python -m pkg.mod resolves inside pkg
            if not m.startswith("."):
                return m
            if not package:
                return None
            level, base = len(m) - len(m.lstrip(".")), package.split(".")
            if level - 1 > len(base) - 1:
                return None
            head = base[:len(base) - (level - 1)]
            return ".".join(head + ([m.lstrip(".")] if m.lstrip(".") else [])) or None
        self.modules |= {(absolute(m), d, group) for m in py.modules if absolute(m) for d in dirs}
        self.ext_uses |= {(absolute(u), d) for u in py.used_ext if absolute(u) for d in dirs if d}
        self.write_templates += py.write_templates
        self.deleted |= py.deleted
        for p, k in py.writes.items():
            self.put(p, k)
        if script:
            self.runs.append((script, set(py.writes)))
        if self.depth < 2:
            for c, ccwd in py.shell_cmds:
                self.absorb(_Sh(c, ccwd, self.failed, self.script_of, self.depth + 1))

    def absorb(self, sub):
        self.reads |= sub.reads
        self.patterns += sub.patterns
        self.mkdirs |= sub.mkdirs
        self.listings += sub.listings
        self.maybe_listings += sub.maybe_listings
        self.unresolved_listing |= sub.unresolved_listing
        self.ext_uses |= sub.ext_uses
        self.unanalysed += sub.unanalysed
        self.write_patterns += sub.write_patterns
        self.modules |= sub.modules
        self.write_templates += sub.write_templates
        self.deleted |= sub.deleted
        self.runs += sub.runs
        for p, k in sub.writes.items():
            self.put(p, k)

    def segment(self, seg, cwd):
        try:
            lex = shlex.shlex(seg, posix=True, punctuation_chars="<>")
            lex.whitespace_split = True
            toks = list(lex)
        except ValueError:
            return cwd
        words, i, red = [], 0, []
        while i < len(toks):
            t = toks[i]
            if t in (">", ">>", ">|", "<", "<<", "<<<", "<>") and i + 1 < len(toks):
                if words and re.fullmatch(r"\d|&", words[-1]):
                    words.pop()              # 2> file / &> file
                red.append((t, toks[i + 1]))
                i += 2
                continue
            words.append(t)
            i += 1
        for op, target in red:
            if target.startswith("&") or op in ("<<", "<<<"):
                continue
            k = _resolve(target, cwd)
            if op == "<":
                if k and _pathlike(target):
                    self.reads.add(k)
            else:
                self.put(k, "edit" if op == ">>" else "full")
        while words and (words[0] in _SH_KEYWORDS or re.fullmatch(r"[A-Za-z_]\w*=.*", words[0]) or words[0] in _SH_PREFIX
                         or words[0] == "timeout"):
            if words[0] == "timeout":
                words = words[1:]
                while words and (words[0].startswith("-") or re.fullmatch(r"\d+(?:\.\d+)?[smhd]?", words[0])):
                    words = words[1:]
            else:
                words = words[1:]
        if not words:
            return cwd
        head, rest = posixpath.basename(words[0]), words[1:]
        files = [w for w in rest if not w.startswith("-")]
        if head == "popd":
            return None
        if head in ("cd", "pushd"):
            return _cd(files[0] if files else None, cwd)
        if head == "for":
            if "in" in rest:
                for w in rest[rest.index("in") + 1:]:
                    if _wild(w):
                        kd = _resolve(_static_dir(w), cwd)
                        if kd:
                            self.listings.append((kd, False))
            return cwd
        if head in _SH_DELETE:
            self.deleted |= {k for k in (_resolve(f, cwd) for f in files) if k}
            return cwd
        if head == "mkdir":
            self.mkdirs |= {k for k in (_resolve(f, cwd) for f in files) if k}
            return cwd
        if head in ("soffice", "libreoffice", "lowriter", "localc", "loffice", "simpress") and "--convert-to" in rest:
            i = rest.index("--convert-to")
            fmt = rest[i + 1] if i + 1 < len(rest) else ""
            ext = fmt.split(":")[0]
            outdir = rest[rest.index("--outdir") + 1] if "--outdir" in rest and rest.index("--outdir") + 1 < len(rest) else "."
            skipv = {i + 1} | ({rest.index("--outdir") + 1} if "--outdir" in rest else set())
            for j_, w in enumerate(rest):
                if j_ in skipv or w.startswith("-") or not ext:
                    continue
                self.read_token(w, cwd)
                stem = posixpath.splitext(posixpath.basename(w))[0]
                if _wild(w):
                    self.write_patterns.append((posixpath.join(_resolve(outdir, cwd) or "", "*." + ext), "uncertain" if self.failed else "full")) \
                        if _resolve(outdir, cwd) else None
                elif stem:
                    self.put(_resolve(posixpath.join(outdir, stem + "." + ext), cwd), "full")
            return cwd
        if head == "unzip":
            dest, j_, zipf, members = None, 0, None, []
            while j_ < len(rest):
                w = rest[j_]
                if w == "-d" and j_ + 1 < len(rest):
                    dest, j_ = rest[j_ + 1], j_ + 2
                    continue
                if w.startswith("-"):
                    j_ += 1
                    continue
                if zipf is None:
                    zipf = w
                else:
                    members.append(w)
                j_ += 1
            if zipf:
                self.read_token(zipf, cwd)
            for mbr in members:
                if not _wild(mbr):
                    self.put(_resolve(posixpath.join(dest or ".", mbr), cwd), "full")
            if dest and not members:
                self.put_tree(dest, cwd)
            return cwd
        if head == "tar" and rest and re.match(r"-?[A-Za-z]*x", rest[0]):
            dest = rest[rest.index("-C") + 1] if "-C" in rest and rest.index("-C") + 1 < len(rest) else None
            for j_, w in enumerate(rest[1:], 1):
                if rest[j_ - 1] in ("-f", "--file") or (j_ == 1 and "f" in rest[0] and not w.startswith("-")):
                    self.read_token(w, cwd)
                    break
            if dest:
                self.put_tree(dest, cwd)
            return cwd
        if head == "zip" and files:
            out = files[0]
            self.put(_resolve(out, cwd), "full")
            for w in files[1:]:
                self.read_token(w, cwd)
                if not _wild(w) and "$" not in w and any(re.fullmatch(r"-[A-Za-z]*r[A-Za-z]*", x) for x in rest):
                    k = _resolve(w, cwd)
                    if k and k not in (".", WS):
                        rx = _glob_regex(posixpath.join(k, "**"))
                        if rx:
                            self.patterns.append(rx)    # zip -r out.zip dir: every file under dir is read
            return cwd
        if head in _SH_SILENT:
            return cwd
        if head == "tee":
            for f in files:
                self.put(_resolve(f, cwd), "edit" if any(re.fullmatch(r"-[A-Za-z]*a[A-Za-z]*|--append", w) for w in rest) else "full")
            return cwd
        if head == "find" and ("-delete" in rest or any(
                w == "-exec" and i + 1 < len(rest) and posixpath.basename(rest[i + 1]) in ("rm", "unlink")
                for i, w in enumerate(rest))):
            self.find_deletes(rest, cwd)
            return cwd
        if head in _SH_LISTING:
            if head == "find":
                stop = next((i for i, w in enumerate(rest) if w.startswith(("-", "!", "("))), len(rest))
                dirs = list(rest[:stop]) or ["."]
            else:
                dirs = files or ["."]
            recursive = head != "ls" or any(re.fullmatch(r"-[A-Za-z]*R[A-Za-z]*|--recursive", w) for w in rest)
            for d in dirs:
                if "$" in d or "`" in d or "__ARG__" in d:
                    self.unresolved_listing = True      # a listing of a directory that is not known
                    continue
                if _wild(d):
                    kd = _resolve(_static_dir(d), cwd)
                    if kd:
                        self.listings.append((kd, True))
                elif _resolve(d, cwd):
                    self.listings.append((_resolve(d, cwd), recursive))
            return cwd
        if head in ("sed", "perl") and any(re.fullmatch(r"-[a-zA-Z]*i\S*|--in-place\S*", w) for w in rest):
            if files:
                self.put(_resolve(files[-1], cwd), "edit")
            return cwd
        if head in ("cp", "mv", "install", "ln", "rsync") and len(files) >= 2:
            dst = files[-1]
            for src in files[:-1]:
                self.read_token(src, cwd)
                self.put(_resolve(posixpath.join(dst, posixpath.basename(src)), cwd), "full")
            self.put(_resolve(dst, cwd), "full")
            return cwd
        if head in ("curl", "wget", "gcc", "cc", "clang", "g++", "sort", "pandoc", "go", "rustc", "javac"):
            outs = {rest[j + 1] for j, w in enumerate(rest[:-1]) if w in ("-o", "-O", "--output", "--output-document")}
            for o in outs:
                self.put(_resolve(o, cwd), "full")
            for w in files:
                if not re.match(r"[a-z]+://", w) and w not in outs:
                    self.read_token(w, cwd)
            return cwd
        if head == "pdftotext":
            pos, j = [], 0
            while j < len(rest):
                if rest[j] in _PDFTOTEXT_VALUED:
                    j += 2
                    continue
                if not rest[j].startswith("-"):
                    pos.append(rest[j])
                j += 1
            if pos:
                self.read_token(pos[0], cwd)
                if len(pos) > 1 and pos[1] != "-":
                    self.put(_resolve(pos[1], cwd), "full")
            return cwd
        if head == "ffmpeg" and files:
            ins = {rest[j + 1] for j, w in enumerate(rest[:-1]) if w == "-i"}
            for w in ins:
                self.read_token(w, cwd)
            if files[-1] not in ins:
                self.put(_resolve(files[-1], cwd), "full")
            return cwd
        if head in ("convert", "magick") and len(files) >= 2:
            for w in files[:-1]:
                self.read_token(w, cwd)
            self.put(_resolve(files[-1], cwd), "full")
            return cwd
        if _SH_INTERPRETERS.match(head):
            script, j = None, 0
            while j < len(rest):
                w = rest[j]
                if w == "-m" and j + 1 < len(rest):
                    if cwd is not None and head.startswith("python"):
                        self.run_module(rest[j + 1], cwd, rest[j + 2:])
                    elif cwd is not None:
                        self.modules.add((rest[j + 1], cwd, frozenset({cwd})))
                    return cwd
                if w in ("-c", "-", "-e") or w.startswith("<<"):
                    break
                if w.startswith("-"):
                    j += 1
                    continue
                script = w
                break
            if script and "$" not in script and _resolve(script, cwd):
                k = _resolve(script, cwd)
                self.reads.add(k)
                if head.startswith("python") and k.endswith(".py"):
                    code = self.script_text(k)
                    if code is not None:   # its arguments are whatever the script makes of sys.argv
                        self.python(code, cwd, k, _abs_dir(posixpath.dirname(k) or "."), [script] + rest[j + 1:])
                    else:
                        self.runs.append((k, None))
                    return cwd
                if head in ("bash", "sh", "zsh"):
                    text = self.script_text(k)
                    if text is not None and self.depth < 2:     # the script's own commands, from the same directory
                        sub = _Sh(text, cwd, self.failed, self.script_of, self.depth + 1)
                        self.absorb(sub)
                        self.runs.append((k, set(sub.writes)))
                    else:
                        self.runs.append((k, None))
                for w in rest[j + 1:]:
                    if not w.startswith("-"):
                        self.read_token(w, cwd)
            return cwd
        if "/" in words[0] and "$" not in words[0] and _resolve(words[0], cwd):
            self.reads.add(_resolve(words[0], cwd))
        for w in files:
            self.read_token(w, cwd)
        return cwd

    def run_module(self, mod, cwd, args):
        """python -m mod: the packages above it are imported, the module itself (or pkg/__main__.py) runs as the main
        program with the working directory first on sys.path."""
        parts = mod.split(".")
        if len(parts) > 1:
            self.modules.add((".".join(parts[:-1]), cwd, frozenset({cwd})))
        for cand in (posixpath.join(cwd, *parts) + ".py", posixpath.join(cwd, *parts, "__main__.py")):
            k = _resolve(cand, cwd)
            code = self.script_text(k) if k else None
            if code is not None:
                if cand.endswith("__main__.py"):
                    self.modules.add((mod, cwd, frozenset({cwd})))      # pkg/__init__.py runs first
                self.reads.add(k)
                package = mod if cand.endswith("__main__.py") else ".".join(parts[:-1])
                self.python(code, cwd, k, cwd, [cand] + list(args), package=package or None)
                return
        self.modules.add((mod, cwd, frozenset({cwd})))
        for cand in (posixpath.join(cwd, *parts) + ".py", posixpath.join(cwd, *parts, "__main__.py")):
            k = _resolve(cand, cwd)
            if k:
                self.runs.append((k, None))     # content not known: what an earlier run of it wrote may be rewritten

    def read_token(self, w, cwd):
        if "$" in w or "`" in w:
            return
        if _wild(w):
            rx = _rooted_pattern(w, cwd)
            if rx:
                self.patterns.append(rx)
        elif _pathlike(w) and _resolve(w, cwd):
            self.reads.add(_resolve(w, cwd))


# ------------------------------------------------------------------------------------------------ the run
class _Info:
    """What one step reads, writes, lists, deletes and creates."""

    def __init__(self):
        self.reads, self.writes, self.patterns, self.mkdirs, self.listings = set(), {}, [], set(), []
        self.modules, self.write_templates, self.deleted, self.runs = set(), [], set(), []
        self.ext_uses, self.maybe_listings, self.unresolved_listing = set(), [], False
        self.unanalysed, self.write_patterns = [], []


def _prefix_mkdirs(code, line, cwd):
    """The directories Python `code` creates in its module-level statements that end before the one
    holding `line` (the statement the uncaught exception escaped from; what it did itself before raising is unknown)."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return set()
    stmt = next((s for s in tree.body if s.lineno <= line <= (getattr(s, "end_lineno", None) or s.lineno)), None)
    if stmt is None:
        return set()
    start = min([stmt.lineno] + [d.lineno for d in getattr(stmt, "decorator_list", [])])
    prefix = "\n".join(_NEWLINE.split(code)[:start - 1])
    if not prefix.strip():
        return set()
    try:
        py = _python(prefix, cwd)
    except (Exception, RecursionError):  # noqa: BLE001 - not analysable: nothing is known to have run
        return set()
    return set(py.mkdirs) if py is not None else set()


class _Run:
    def __init__(self, steps, rows, prompt, gold_dir=None, trace=None, failed_gate=False, snapshots=None):
        self.failed_gate, self.snapshots = failed_gate, (Path(snapshots) if snapshots else None)
        self.steps, self.rows, self.prompt = steps, rows, prompt or ""
        self.n = len(steps)
        self.executed = [s.get("ok") is not False for s in steps]          # the call ran (its writes happened)
        self.eligible = [r["label"] in ("有效", "冗余") and e for r, e in zip(rows, self.executed)]
        self.args = [_args(s) for s in steps]
        self.outs = [_out(s) for s in steps]
        self.calls = []
        for k, s in enumerate(steps):
            try:
                self.calls.append(json.dumps([s.get("tool"), self.args[k]], sort_keys=True, ensure_ascii=False, default=str))
            except (ValueError, TypeError, RecursionError):
                self.calls.append(str(k))
        materials = Path(gold_dir).parent / "materials" if gold_dir else None
        self.materials = materials if materials is not None and materials.is_dir() else None
        self.info, script_writes, seen_written = [], {}, set()
        for k in range(self.n):            # in order: script_of(k) looks only at the writes of earlier steps
            try:
                inf = self._analyse(k)
            except (Exception, RecursionError):  # noqa: BLE001 - one odd step must not break labelling
                inf = _Info()      # not analysable: whatever it names that the run wrote may have been rewritten
                if self.executed[k]:
                    inf.writes = {p: "uncertain" for p in seen_written if p and p in self.calls[k]}
            for script, wrote in inf.runs:   # a run of a script whose content is unknown may rewrite what it wrote before
                if wrote is None:
                    for p in script_writes.get(script, ()):
                        inf.writes.setdefault(p, "uncertain")
                else:
                    script_writes.setdefault(script, set()).update(wrote)
            if self.rows[k]["label"] == "重复" and steps[k].get("tool") not in ("write", "edit"):
                inf.writes = {p: "uncertain" for p in inf.writes}     # an identical re-run: holds the place, never credited
            saved = _TRUNCATED.search(self.outs[k][:1200] + "\n" + self.outs[k][-1200:]) if self.executed[k] else None
            if saved and posixpath.basename(saved.group(1)) == f"step_{steps[k].get('step')}.txt":
                inf.writes.setdefault(_key(saved.group(1)), "full")   # the harness saved this step's full output
            for text in inf.unanalysed:    # code whose analysis failed may have rewritten what it names
                for p0 in seen_written:
                    if p0 and p0 in text:
                        inf.writes.setdefault(p0, "uncertain")
            seen_written |= set(inf.writes)
            self.info.append(inf)
        self._images(gold_dir, trace)
        self.written, self.deletions, self.tree_writes = {}, [], []
        for k, inf in enumerate(self.info):
            for p in inf.writes:
                self.written.setdefault(p, []).append(k)
            for d in inf.deleted:
                if d:
                    self.deletions.append((k, d.rstrip("/") or d, _glob_regex(d) if _wild(d) else None))
            for pat, kind in inf.write_patterns:
                rx = _glob_regex(pat)
                if rx is not None:
                    self.tree_writes.append((k, rx, kind))      # an extracted archive / converted batch: files unknown
        self._closure = {}
        # the step that first created each directory (mkdir) the run had not seen before; later writes into it use it
        self.dir_creator, seen = {}, set()
        for k, inf in enumerate(self.info):
            if not self.executed[k]:
                continue
            mkdirs, writes = inf.mkdirs, inf.writes
            if self.failed_gate and self.died(k):
                # The process died with a traceback, so the code after the failing
                # statement never ran: only a directory it is shown to have created counts as created here, and a file it
                # failed part-way to write (uncertain) only shows its directory existed when the snapshot has the file
                ran = self.ran_mkdirs(k)
                mkdirs = {d for d in mkdirs if d.rstrip("/") in ran or self.snapshot_has(k, d.rstrip("/"), True)}
                writes = {p: kd for p, kd in writes.items() if kd != "uncertain" or self.snapshot_has(k, p)}
            for d in sorted(mkdirs):
                d = d.rstrip("/")
                if d and d not in seen and d not in (".", WS) and self.is_material(d) is not True:
                    self.dir_creator.setdefault(d, k)
            seen |= {d.rstrip("/") for d in mkdirs}
            seen |= {d or "." for d, _ in inf.listings if not self.missing(k, d or ".") and not self.empty_listing(k)}
            for p in writes:
                q = posixpath.dirname(p)
                while q and q not in ("/", "."):
                    seen.add(q)
                    q = posixpath.dirname(q)

    def died(self, k):
        """Step k is a python / shell command whose process died with an uncaught exception: its
        output has a Python traceback and reports a non-zero exit status."""
        if self.steps[k].get("tool") not in ("python", "shell", "bash"):
            return False
        out = self.outs[k]
        ends = (out[:4000], out[-4000:])
        return any(_TRACEBACK.search(t) for t in ends) and any(_EXIT_NONZERO.search(t) for t in ends)

    def ran_mkdirs(self, k):
        """The directories a step whose process died (died(k)) is known to have created before it
        died: shell mkdir commands before its first python call, and the module-level code before the statement the
        traceback names (the python tool's own program; in a shell command with a single python call, its heredoc / -c
        body or the script it runs). Anything else is not known to have run."""
        a, out = self.args[k], self.outs[k]
        tb = [m.end() for m in _TRACEBACK.finditer(out)]
        frame = _TB_MODULE_FRAME.search(out, tb[-1]) if tb else None   # outermost frame of the exception that ended it
        where = (frame.group(1), int(frame.group(2))) if frame else (None, 0)
        cwd = _cwd(a)
        try:
            if self.steps[k].get("tool") == "python":
                if where[0] and re.fullmatch(r"/tmp/teb_\w+\.py", where[0]):
                    return {d.rstrip("/") for d in _prefix_mkdirs(str(a.get("code") or ""), where[1], cwd)}
                return set()
            cmd = str(a.get("command") or "")[:400_000]
            flat = _strip_bodies(cmd) if ("<<" in cmd or "-c" in cmd or "#" in cmd) else cmd
            calls = list(_INTERP_CALL.finditer(flat))
            if not calls:
                return set()
            made = set(_Sh(flat[:calls[0].start()], cwd, False, lambda p: None).mkdirs)
            if where[0] and len(calls) == 1:
                here = _lead_cwd(flat[:calls[0].start()], cwd)
                code = None
                if where[0] == "<stdin>":
                    m = _HEREDOC_PY.search(cmd)
                    code = m.group(2) if m else None
                elif where[0] == "<string>":
                    m = _PYC.search(cmd)
                    code = (m.group(1)[1:-1].replace('\\"', '"') if m.group(1).startswith('"') else m.group(1)[1:-1]) \
                        if m else None
                elif here is not None:
                    p = _key(where[0], here)
                    code = _heredoc_files(cmd, cwd).get(p)
                    if code is None:
                        code = self.script_of(p, k)
                if code is not None and here is not None:
                    made |= _prefix_mkdirs(code, where[1], here)
            return {d.rstrip("/") for d in made}
        except (Exception, RecursionError):  # noqa: BLE001 - not analysable: nothing is known to have run
            return set()

    def snapshot_has(self, k, path, under=False):
        """The run's snapshot of step k lists `path` (under=True: a file inside directory `path`) as
        created or changed by that step. False without a snapshot."""
        if self.snapshots is None or self.steps[k].get("step") is None:
            return False
        try:
            changed = json.loads((self.snapshots / f"step_{self.steps[k]['step']}" / "_manifest.json").read_text()).get("changed") or []
        except (OSError, ValueError, AttributeError):
            return False
        full = _abs_dir(path) if path not in ("", ".") else WS
        keys = {full, path.rstrip("/")}       # current layout: absolute paths; older layout: workspace-relative
        if under:
            return any(isinstance(c, str) and any(c.startswith(x + "/") for x in keys) for c in changed)
        return any(c in keys for c in changed)

    def writers_of(self, p):
        """steps that wrote file p: by name, or by extracting / converting into a tree that holds it."""
        ws = set(self.written.get(p, ()))
        ws |= {k for k, rx, _ in self.tree_writes if rx.match(p)}
        return sorted(ws)

    def write_kind(self, k, p):
        if p in self.info[k].writes:
            return self.info[k].writes[p]
        kinds = [kd for kk, rx, kd in self.tree_writes if kk == k and rx.match(p)]
        return "uncertain" if "uncertain" in kinds or not kinds else "full"

    def deleted_between(self, p, k, j):
        """was file p removed by a step after k and before j: the file itself, a directory above it (rm -r, rmtree),
        or a wildcard / glob matching it or a directory above it."""
        if not self.deletions:
            return False
        ups = [p]
        while "/" in ups[-1].strip("/"):
            ups.append(posixpath.dirname(ups[-1]))
        for dk, d, rx in self.deletions:
            if k < dk < j and (d in ups or d == "." or (rx is not None and any(rx.match(a) for a in ups))):
                return True
        return False

    def script_of(self, path, before, depth=0):
        """the content of `path` as the latest change before step `before` left it (None if unknown)."""
        if depth > 20:
            return None
        for k in range(min(before, len(self.info)) - 1, -1, -1):
            if path not in self.info[k].writes or not self.executed[k]:
                continue
            a, tool = self.args[k], self.steps[k].get("tool")
            if tool == "write":
                c = a.get("content")
                return c if isinstance(c, str) else None
            if tool == "edit":
                base = self.script_of(path, k, depth + 1)
                old, new = a.get("old_string", a.get("oldString")), a.get("new_string", a.get("newString"))
                if base is None or not isinstance(old, str) or not isinstance(new, str) or not old:
                    return None
                if a.get("replace_all") in (True, "true", "True"):
                    return base.replace(old, new) if old in base else None
                return base.replace(old, new, 1) if base.count(old) == 1 else None
            if tool in ("shell", "bash"):
                appends = set()
                body = _heredoc_files(str(a.get("command") or ""), _cwd(a), appends).get(path)
                if body is not None and path in appends:
                    base = self.script_of(path, k, depth + 1)
                    return None if base is None else base + "\n" + body
                if body is not None:
                    return body
            return None
        return None

    def _analyse(self, k):
        s, a, inf = self.steps[k], self.args[k], _Info()
        if not self.executed[k]:
            return inf
        tool, cwd = s.get("tool"), _cwd(a)
        out = self.outs[k]
        failed = bool(_FAILED.search(out[-4000:]) or _FAILED.search(out[:4000]))
        if tool in ("write", "edit"):
            p = _key(a.get("path") or a.get("filePath") or a.get("file_path"), cwd)
            if p:
                inf.writes[p] = "full" if tool == "write" else "edit"
            return inf
        if tool == "python":
            sh = _Sh("", cwd, failed, lambda p: self.script_of(p, k))
            sh.python(str(a.get("code") or ""), cwd)
        elif tool in ("shell", "bash"):
            sh = _Sh(str(a.get("command") or ""), cwd, failed, lambda p: self.script_of(p, k))
        else:
            sh = None
        if sh is not None:
            for f in ("reads", "writes", "patterns", "mkdirs", "listings", "modules", "write_templates", "deleted", "runs",
                      "ext_uses", "maybe_listings", "unresolved_listing", "unanalysed", "write_patterns"):
                setattr(inf, f, getattr(sh, f))
            return inf
        if tool == "glob":
            base = a.get("path") if isinstance(a.get("path"), str) and a.get("path") else "."
            pat = str(a.get("pattern") or "")
            static = re.split(r"[*?\[]", pat, 1)[0]
            inf.listings.append((_key(posixpath.join(base, posixpath.dirname(static)) if posixpath.dirname(static) else base, cwd),
                                 "**" in pat or "/" in pat[len(static):]))
            return inf
        if tool in ("list", "ls") or (tool == "read" and ("<type>directory</type>" in out[:3000] or "<entries>" in out[:3000])):
            inf.listings.append((_key(a.get("path") or a.get("filePath") or ".", cwd), False))
            return inf
        for field in INPUT_ARG_KEYS:
            v = a.get(field)
            if isinstance(v, str) and v and not _wild(v):
                inf.reads.add(_key(v, cwd))
        for field in OUTPUT_ARG_KEYS:
            v = a.get(field)
            if isinstance(v, str) and v:
                inf.writes[_key(v, cwd)] = "full"
        saved = _out_json(s).get("saved_to")
        if isinstance(saved, str) and saved:
            inf.writes[_key(saved, cwd)] = "full"
        return inf

    def _images(self, gold_dir, trace=None):
        """Add image files whose names need loops / functions to work out (provenance's symbolic tracer)."""
        try:
            tr = trace if trace is not None and len(trace.steps) == self.n and all(
                a is b for a, b in zip(trace.steps, self.steps)) else _Trace(self.steps, gold_dir)
            for k in range(self.n):
                if not self.executed[k] or self.steps[k].get("tool") not in ("python", "shell", "bash"):
                    continue
                failed = bool(_FAILED.search(self.outs[k][-4000:]))
                for p in tr.writes(k):
                    if p and not p.startswith("\0") and p not in self.info[k].writes:
                        self.info[k].writes[p] = "uncertain" if failed or self.rows[k]["label"] == "重复" else "full"
        except (Exception, RecursionError):  # noqa: BLE001 - the tracer is a best-effort supplement
            pass

    def modules_of(self, j):
        """the module files the run wrote that step j's code loads, following their own imports (up to 4 rounds). A
        module file runs as imported code: its module-level statements, plus only the functions and classes an importer
        uses (`from m import f` / `m.f`; all of them after `from m import *`); imports inside methods never count (lazy
        imports). A relative import counts only in a module that is part of a package (an __init__.py, or reached as
        pkg.mod or by a relative import). A top-level module name that resolves to files the run wrote in more than one
        search directory is ambiguous (only the first on sys.path loads) and loads nothing."""
        if j in self._closure:
            return self._closure[j]

        def written(path):
            return any(w < j for w in self.written.get(path, ()))
        pairs = set(self.info[j].modules)        # (dotted name, search directory, the process's search path)
        uses = set(self.info[j].ext_uses)        # (dotted name the importer uses, search directory)
        in_pkg, loaded, analysed = set(), set(), {}
        for _ in range(4):
            before = (len(pairs), len(uses), len(loaded), len(analysed))
            tops = {}
            for m, d, g in pairs:
                top = m.split(".")[0]
                if any(written(_key(posixpath.join(d, top) + s)) for s in (".py", "/__init__.py")):
                    tops.setdefault((top, g), set()).add(d)
            for m, d, g in sorted(pairs, key=lambda x: (x[0], x[1], sorted(x[2]))):
                parts = m.split(".")
                if len(tops.get((parts[0], g), ())) > 1 and (m, d) not in in_pkg:
                    continue        # found in two directories of one process's search path
                for i in range(1, len(parts) + 1):
                    base = posixpath.join(d, *parts[:i])
                    for path, is_init in ((_key(base + ".py"), False), (_key(base + "/__init__.py"), True)):
                        if not written(path):
                            continue
                        loaded.add(path)
                        exp = self._exported(uses, ".".join(parts[:i]), d)
                        prev = analysed.get(path, _MISSING)
                        if prev is not _MISSING and (prev is None or (exp is not None and exp <= prev)):
                            continue
                        exp = None if exp is None or prev is None else (exp | (set() if prev is _MISSING else prev))
                        analysed[path] = exp
                        code = self.script_of(path, j)
                        here = _abs_dir(posixpath.dirname(path) or ".")
                        try:
                            py = _python(code, here, main=False, exported=exp) if code is not None else None
                        except (Exception, RecursionError):  # noqa: BLE001 - an unanalysable module loads nothing more
                            py = None
                        if py is None:
                            continue
                        package = is_init or i >= 2 or (m, d) in in_pkg
                        g2 = frozenset(g | py.syspath)     # the same process; sys.path additions join it
                        for names, is_pairs in ((py.modules, True), (py.used_ext, False)):
                            for mm in names:
                                if not mm.startswith("."):     # absolute: the importer's search path
                                    if is_pairs:
                                        pairs.update((mm, dd, g2) for dd in g2)
                                    else:
                                        uses.update((mm, dd) for dd in g2)
                                elif package:                  # relative: from this module's own package
                                    pkg = here
                                    for _ in range(len(mm) - len(mm.lstrip(".")) - 1):
                                        pkg = posixpath.dirname(pkg)
                                    rest = mm.lstrip(".")
                                    if rest and pkg:
                                        if is_pairs:
                                            pairs.add((rest, pkg, g2))
                                            in_pkg.add((rest, pkg))
                                        else:
                                            uses.add((rest, pkg))
            if (len(pairs), len(uses), len(loaded), len(analysed)) == before:
                break
        self._closure[j] = loaded
        return loaded

    @staticmethod
    def _exported(uses, modname, d):
        """the top-level names of module `modname` (in search dir d) that importers use; None after `import *`."""
        out = set()
        for u, dd in uses:
            if dd != d:
                continue
            if u == modname + ".*":
                return None
            if u.startswith(modname + "."):
                out.add(u[len(modname) + 1:].split(".")[0])
        return out

    def uses(self, j, p):
        inf = self.info[j]
        if p in inf.reads or any(rx.match(p) for rx in inf.patterns):
            return True
        if p.endswith(".py") and inf.modules:
            return p in self.modules_of(j)
        return False

    def is_material(self, rel):
        if self.materials is None or not rel or rel.startswith("/") or ".." in rel.split("/"):
            return None
        try:
            return (self.materials / rel).exists()
        except (OSError, ValueError):
            return None

    def created(self, before):
        """directories the run created or first wrote into (other than the workspace root) before step `before`;
        a directory some listing showed before the run first wrote into it already existed."""
        listed = set()
        out = set()
        for k in range(before):
            inf = self.info[k]
            new = {posixpath.dirname(p) for p in inf.writes if not p.startswith("\0") and "/" in p}
            new |= inf.mkdirs | {posixpath.dirname(t) for t in inf.write_templates}
            shown = {d or "." for d, _ in inf.listings if not self.missing(k, d or ".") and not self.empty_listing(k)}
            out |= {d for d in new if d not in listed and not (d in shown and d not in inf.mkdirs)}
            listed |= shown
        return out

    def empty_listing(self, k):
        """step k's listing came back empty (glob [] / 'No files found'): no evidence the directory had anything."""
        o = re.sub(r"\(exit code \d+\)", "", self.outs[k]).strip()
        return o in ("", "[]", "set()", "()", "{}", "(no output)", "total 0") or o.startswith("No files found")

    def missing(self, k, d):
        """step k's output says directory d does not exist (a failed ls / find / read)."""
        out = self.outs[k]
        if not re.search(r"No such file or directory|cannot access|not found|does not exist|FileNotFoundError", out):
            return False
        name = posixpath.basename(d.rstrip("/")) or d
        return any(name in line for line in out.splitlines()
                   if re.search(r"No such file or directory|cannot access|not found|does not exist|FileNotFoundError", line))


def _named(text, name):
    """`name` occurs in `text` as a whole name (ASCII word boundaries: a CJK name inside CJK text still counts)."""
    return bool(name) and name in text and \
        re.search(r"(?<![A-Za-z0-9_.\-])" + re.escape(name) + r"(?![A-Za-z0-9_\-])", text) is not None


def _entry(out, root_abs, root_rel, sub):
    """is `sub` (a path relative to a listed directory) shown as an entry: at a line / word start, after ./, or after
    the listed directory's own path."""
    if sub not in out:
        return False
    s = re.escape(sub)
    prefixes = [r"(?:^|(?<=[\s\"'\[,(]))(?:\./)?"]
    prefixes.append(re.escape(root_abs.rstrip("/") + "/"))
    if root_rel not in (".", ""):
        prefixes.append(r"(?:^|(?<=[\s\"'\[,(]))(?:\./)?" + re.escape(root_rel.rstrip("/") + "/"))
    return re.search(r"(?m)(?:" + "|".join(prefixes) + r")" + s + r"(?![\w\-.]*\w)", out) is not None


def _ls_r_sections(out, cwd):
    """for `ls -R` style output: {directory key: block text} from 'dir:' header lines."""
    sec, cur, buf = {}, None, []
    for line in out.splitlines()[:5000]:
        m = re.match(r"^(\S[^:]{0,300}):\s*$", line)
        if m and not re.match(r"^total \d", line):
            if cur is not None:
                sec[cur] = "\n".join(buf)
            cur, buf = _key(m.group(1).strip("'\""), cwd), []
        elif cur is not None:
            buf.append(line)
    if cur is not None:
        sec[cur] = "\n".join(buf)
    return sec


def credit(steps, rows, prompt, gold_dir=None, trace=None, failed_gate=True, snapshots=None):
    """prompt: the task prompt; None turns off the
    'reveals' rule (without the prompt a listing cannot be told apart from a name the task already gave). gold_dir: the
    task's gold/ folder (its materials/ tells which entries the starting workspace had).
    failed_gate (False turns this rule off): a step whose process died with
    a traceback (_Run.died) created only the directories it is shown to have created - by the code that ran before the
    failing statement (_Run.ran_mkdirs) or by its snapshot holding a file inside the directory (snapshots: the run's
    snapshots/ folder) - so it is not credited for, and does not take the place of the real creator of, a directory its
    unexecuted code would have made; a file it failed part-way to write (already never credited) no longer marks that
    file's directory as existing unless its snapshot has the file."""
    run = _Run(steps, rows, prompt, gold_dir, trace, failed_gate, snapshots)
    n = run.n
    credited: dict[int, list] = {}

    def original(k):
        """an identical repeat of a write / edit stands for the first identical call; other repeats for nobody."""
        if rows[k]["label"] != "重复":
            return k
        if steps[k].get("tool") not in ("write", "edit"):
            return None
        return next((i for i in range(k) if run.executed[i] and run.calls[i] == run.calls[k] and rows[i]["label"] != "重复"), None)

    def give(k, j, via):
        if k is None or rows[k]["label"] != "冗余" or not run.eligible[k]:
            return False
        new = k not in credited
        entry = {"step": steps[j]["step"], "via": via}
        credited.setdefault(k, [])
        if entry not in credited[k]:
            credited[k].append(entry)
        return new

    def producers(j):
        found, mine = [], run.info[j].writes
        cands = set(run.written)
        if run.tree_writes:
            cands |= {p for p in run.info[j].reads if p and any(rx.match(p) for _, rx, _ in run.tree_writes)}
        for p in sorted(cands):
            if mine.get(p) in ("full", "uncertain"):
                continue        # a step that rewrites a file is its producer, not a user of the version before
            before = [k for k in run.writers_of(p) if k < j]
            if not before or not run.uses(j, p):
                continue
            k = before[-1]
            kind = run.write_kind(k, p)
            if kind == "uncertain" or run.deleted_between(p, k, j):
                continue        # unknown last version, or deleted since: nobody is credited
            found.append((original(k), f"writes {p}"))
            if kind == "edit":
                for i in reversed(before[:-1]):
                    kd = run.write_kind(i, p)
                    if kd == "uncertain":
                        break
                    if kd == "full":
                        found.append((original(i), f"writes {p}"))
                        break
        if run.dir_creator:     # mkdir of a directory this step writes or reads in
            used = set()
            for p in list(run.info[j].writes) + list(run.info[j].reads):
                q = posixpath.dirname(p or "")
                while q and q not in ("/", "."):
                    used.add(q)
                    q = posixpath.dirname(q)
            for d in sorted(used):
                k = run.dir_creator.get(d)
                if k is not None and k < j and not run.deleted_between(d + "/x", k, j):
                    found.append((original(k), f"creates {d}"))
        return found

    first_shown: dict = {}
    sections_cache: dict = {}

    def sections(k):
        if k not in sections_cache:
            sections_cache[k] = _ls_r_sections(run.outs[k], _cwd(run.args[k])) if run.outs[k].count(":\n") else {}
        return sections_cache[k]

    def shown_by(k, parent, name):
        """'listing' if step k lists directory `parent` and shows `name` as one of its entries; 'mention' if it names
        the entry in any other way (which makes later listings reveal nothing new)."""
        out, call = run.outs[k], run.calls[k]
        file_like = _EXT.search(name) is not None
        stem = name[:_EXT.search(name).start()] if file_like else ""
        if not (stem and len(stem) >= 10 and re.search(r"[\d_\-]", stem)):
            stem = ""           # only a long, specific stem ("file_dispute_4829") names the file without its extension
        if not (_named(out, name) or _named(call, name) or (stem and (_named(out, stem) or _named(call, stem)))):
            return None
        rel = name if parent == "." else parent + "/" + name
        for d, recursive in run.info[k].listings:
            d = d or "."
            d_abs = d if d.startswith("/") else (WS if d == "." else WS + "/" + d)
            if d == parent and _entry(out, d_abs, d, name):
                return "listing"
            if recursive and (d == "." or parent == d or parent.startswith(d + "/")):
                sub = rel if d == "." else rel[len(d) + 1:]
                if _entry(out, d_abs, d, sub):
                    return "listing"
                sec = sections(k)
                if parent in sec and _named(sec[parent], name):
                    return "listing"
        inf = run.info[k]
        for d, recursive in inf.maybe_listings:     # a listing in code that may have run: if it ran, it showed the entry
            d = d or "."
            d_abs = d if d.startswith("/") else (WS if d == "." else WS + "/" + d)
            if d == parent and _entry(out, d_abs, d, name):
                return "mention"
            if recursive and (d == "." or parent == d or parent.startswith(d + "/")) and \
                    _entry(out, d_abs, d, rel if d == "." else rel[len(d) + 1:]):
                return "mention"
        flat = [(d or ".") for d, _ in inf.listings]
        # a flat listing of another directory that has an entry of the same bare name says nothing here - only for a
        # step that lists nothing it could not resolve and reads nothing else (its whole output is those listings)
        if flat and not inf.unresolved_listing and not inf.reads and not any(r for _, r in inf.listings) and \
                parent not in flat and \
                any(_entry(out, d if d.startswith("/") else (WS if d == "." else WS + "/" + d), d, name) for d in flat) and \
                not (_named(out, rel) or _named(call, rel) or ("/" + rel) in out or ("/" + rel) in call):
            return None     # a flat listing of another directory that has an entry of the same name says nothing here
        if file_like or _named(out, rel) or _named(call, rel) or ("/" + rel) in out or (name + "/") in out \
                or ("/" + name) in out or ("/" + rel) in call:
            return "mention"
        return None

    def revealers(j):
        found = []
        if prompt is None:
            return found
        made = run.created(j)
        mine = set(run.info[j].writes) | run.info[j].mkdirs
        for u in run.info[j].reads:
            if not u or u.startswith("/") or u.startswith("\0") or u in mine:
                continue
            if run.is_material(u) is not True and any(w < j for w in run.written.get(u, ())):
                continue
            parts = u.split("/")
            for depth in range(len(parts)):
                parent, name, rel = "/".join(parts[:depth]) or ".", parts[depth], "/".join(parts[:depth + 1])
                if len(name) < 2 or name in (".", ".."):
                    break
                material = run.is_material(rel)
                if material is False or (material is None and (rel in made or parent in made or rel in mine)):
                    break           # not part of the starting workspace: the run made it, nothing was revealed
                if _named(run.prompt, name) or _named(run.prompt, rel):
                    continue
                if (parent, name) not in first_shown:
                    first_shown[(parent, name)] = next((k for k in range(n) if shown_by(k, parent, name)), n)
                k = first_shown[(parent, name)]
                if k >= j or shown_by(k, parent, name) != "listing":
                    continue
                own_args = _named(run.calls[k], name) if _EXT.search(name) else _named(run.calls[k], rel)
                if not own_args and not any((d or ".") == rel for d, _ in run.info[k].listings):
                    found.append((k, f"reveals {rel}"))
        return found

    queue = sorted(k for k in range(n) if rows[k]["label"] == "有效" and run.eligible[k])
    done = set()
    while queue:
        j = queue.pop()
        if j in done:
            continue
        done.add(j)
        for k, via in producers(j) + revealers(j):
            if give(k, j, via):
                queue.append(k)
    return credited
