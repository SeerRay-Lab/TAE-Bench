"""Where an image a step looks at came from: trace solver-made images back to task materials (for rule_check scripts).

Models often reproduce a purpose-built tool with their own code: they crop a map or a PDF page render with PIL / numpy /
OpenCV in one step, save a PNG, and look at it with read / zoom / ocr in a later step. A rule that sees one step cannot
tell which region such a PNG shows. This module reconstructs it from the run's earlier steps (state.history) WITHOUT
executing any submitted code: Python is walked symbolically (literals, arithmetic, comparisons, loops, small functions,
PIL / numpy / cv2 crops, resizes, pastes, saves), shell commands are followed into heredocs, `python3 script.py` (the script
as an earlier step wrote it), cp / mv and plain ImageMagick crops; zoom / document render_page outputs are read from their
JSON. The rule is: never guess. Anything not modelled exactly (an unknown value, a branch whose test is unknown and whose
branches disagree, a while loop, a rotation, an unknown resize, a save of an unknown image, a step that failed, a later
step that may have rewritten the file) makes the affected image untraceable (None) rather than wrong. On top of that the
reconstructed region of a solver-made image is CONFIRMED against the pixels the view step actually returned to the model
(step["images"], from the session export): the region cut from the task material (or the rendered PDF page) must
correlate with the returned image, piece by piece. A view of a solver-made image with no returned image to compare, or
with pixels that do not match, is untraceable.

Coordinates: a source is a task material image (workspace-relative path, its own pixels) or a PDF page
("docs/a.pdf#p3", in PDF points = 1/72 inch, so renders at any dpi are comparable).

DICOM: a DICOM material is a source too (workspace-relative path, its pixel array's own pixels, columns x rows). Models
read it with pydicom (dcmread / read_file -> .pixel_array), rescale / window it element-wise (arithmetic with numbers or
unknown scalars, np.clip, astype, apply_voi_lut ...: geometry unchanged, values not modelled - the pixel check against the
returned image decides), and save a PNG with PIL. Materials of such tasks also include the files the task's env/Dockerfile
COPYs into /workspace. In these tasks only: `python3 <<EOF` heredocs (without "-"), a script written by `cat > f <<EOF` earlier
in the same shell command, sorted(..., key=lambda ...), exact component-wise glob (directories match), np.stack of DICOM
images (a list of them), sys.argv of `python3 script.py literal args`, and the solver's own modules (import X / from X import
f, X.py as an earlier step or an earlier heredoc of the same command wrote it, found in the cwd, /workspace or a directory
added with sys.path.insert / append) are modelled.
The labeller has no pydicom: _dicom_parse reads uncompressed little-endian and JPEG / JPEG 2000 encapsulated single-frame
grayscale DICOM itself (Pillow decodes the codestream); anything else is untraceable.

    from provenance import trace, shows, image_origin, written_images
    trace(step, state)        -> [(source, (l, t, r, b))] shown by a read / zoom / ocr step, or None (not a view, or untraceable)
    shows(step, state, source, point=(x, y) | box=(l, t, r, b), min_cover=0.5, max_share=None) -> bool
                                 the step shows `source` containing the point / at least min_cover of the box; max_share
                                 (0..1) also requires a close-up: the shown part is at most that share of the source's area
                                 (False when the source's area is unknown)
    image_origin(path, state) -> [(source, box)] the image file at `path` holds right now, or None
    written_images(step, state) -> {path: [(source, box)] or None} images this step created
Paths are workspace-relative for files under /workspace, absolute otherwise. Needs state.history;
with an older State only the current step is known (views of task materials still resolve).

Rewrites: a view of a material counts only if no step may have rewritten the file since; Python is
walked by _PyScan, shell text is parsed and walked in execution order by _ShWalk (variables, working directory, branches,
loops, subshells, functions, scripts); a material a modelled step wrote back is solver-made, not a direct view.
"""
import ast as _ast
import json as _json
import posixpath as _pp
import re as _re
import shlex as _shlex
from pathlib import Path as _Path

VIEW_TOOLS = ("read", "zoom", "ocr")
_IMG = _re.compile(r"\.(?:png|jpe?g|webp|bmp|tiff?|gif)$", _re.I)
MAX_LOOP = 500          # iterations interpreted per loop
MAX_ELEMS = 2000        # elements a comprehension / builtin may materialise
MAX_STR = 10000         # characters a string operation may produce
BUDGET = 40000          # statements + expressions interpreted per step


def _key(p, cwd="/workspace"):
    """Workspace-relative for files under /workspace, absolute otherwise ('' if not a path)."""
    p = str(p or "").strip().strip("'\"")
    if not p:
        return ""
    p = _re.sub(r"^/tmp/teb-harness-cwd/", "/workspace/", p)
    cwd = str(cwd or "/workspace")
    if not cwd.startswith("/"):
        cwd = _pp.join("/workspace", cwd)
    full = _pp.normpath(p if p.startswith("/") else _pp.join(cwd, p))
    if full == "/workspace":
        return "."
    return full[len("/workspace/"):] if full.startswith("/workspace/") else full


def _args(step):
    a = step.get("args")
    if isinstance(a, str):
        try:
            a = _json.loads(a)
        except ValueError:
            a = {}
    return a if isinstance(a, dict) else {}


def _out_json(step):
    raw = step.get("output")
    raw = raw if isinstance(raw, str) else _json.dumps(raw or "")
    i = raw.find("{")
    if i < 0:
        return {}
    try:
        o, _ = _json.JSONDecoder().raw_decode(raw[i:])
    except ValueError:
        return {}
    return o if isinstance(o, dict) else {}


def _ok(step):
    return step.get("ok") is not False


def _ran(step):
    """the step's code may have run, at least in part - it succeeded, or it is a python /
    shell call the tool server killed or lost while it ran (EXEC_TIMEOUT, TOOL_FAILED: what it wrote before is there).
    Calls refused before they ran (budget, invalid arguments) did not run."""
    if _ok(step):
        return True
    if step.get("tool") not in ("python", "shell"):
        return False
    code = str(step.get("error_code") or "")
    if code:
        return code in ("EXEC_TIMEOUT", "TOOL_FAILED")
    return _re.search(r"EXEC_TIMEOUT|exceeded timeout_ms", str(step.get("output") or "") + " " +
                      str(step.get("error_message") or "")) is not None


def _compiles(code):
    """False when Python code does not compile, True when it does, None when the labeller cannot tell. compile(), not ast.parse - the compiler also rejects code the parser accepts ('await' / 'return' /
    'break' outside their block, a name assigned before its global declaration, a duplicate argument, nonlocal at module
    level). The labeller and the exec server both run Python 3.12. Nothing runs here: the code is only compiled
    (its SyntaxWarnings are silenced)."""
    import warnings
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            compile(code, "<teb>", "exec", dont_inherit=True)
    except (SyntaxError, ValueError):
        return False
    except (RecursionError, MemoryError, OverflowError):
        return None
    return True


def _not_compiled(step):
    """A python tool step whose program did not compile (its output ends with the SyntaxError and the code does not
    compile, _compiles): nothing of it ran."""
    if step.get("tool") != "python":
        return False
    out = str(step.get("output") or "")
    if not _re.search(r"\n(?:SyntaxError|IndentationError|TabError):[^\n]*\s*(?:\(exit code [1-9]\d*\))?\s*$", out) or \
            "Traceback (most recent call last)" in out:
        return False
    return _compiles(str(_args(step).get("code") or "")) is False


# ------------------------------------------------------------------------------------------------ DICOM materials
_DCM_LONG = {b"OB", b"OW", b"OF", b"SQ", b"UT", b"UN", b"UC", b"UR", b"OD", b"OL", b"OV", b"SV", b"UV"}
_DCM_NATIVE = {"1.2.840.10008.1.2", "1.2.840.10008.1.2.1"}
_DCM_PIL = {"1.2.840.10008.1.2.4.50", "1.2.840.10008.1.2.4.51", "1.2.840.10008.1.2.4.90", "1.2.840.10008.1.2.4.91"}


def _is_dicom(path):
    try:
        with open(path, "rb") as fh:
            fh.seek(128)
            return fh.read(4) == b"DICM"
    except OSError:
        return False


def _dicom_parse(path, pixels=False):
    """Minimal read-only DICOM reader: {"rows", "cols"} (+ "array": float numpy frame with pixels=True) for single-frame
    grayscale little-endian files, uncompressed or JPEG / JPEG 2000 encapsulated; None for anything else."""
    import struct
    try:
        data = _Path(path).read_bytes()
    except OSError:
        return None
    if len(data) < 132 or data[128:132] != b"DICM":
        return None
    try:
        pos, meta = 132, {}
        while pos + 8 <= len(data) and struct.unpack_from("<H", data, pos)[0] == 2:     # file meta: explicit VR LE
            e = struct.unpack_from("<H", data, pos + 2)[0]
            if data[pos + 4:pos + 6] in _DCM_LONG:
                ln, off = struct.unpack_from("<I", data, pos + 8)[0], pos + 12
            else:
                ln, off = struct.unpack_from("<H", data, pos + 6)[0], pos + 8
            meta[e] = data[off:off + ln]
            pos = off + ln
        ts = meta.get(0x10, b"").rstrip(b"\0 ").decode("ascii", "replace")
        if ts not in _DCM_NATIVE and ts not in _DCM_PIL:
            return None
        implicit = ts == "1.2.840.10008.1.2"
        want = {(0x28, 0x10): "rows", (0x28, 0x11): "cols", (0x28, 0x02): "samples", (0x28, 0x100): "bits",
                (0x28, 0x103): "signed", (0x28, 0x08): "frames"}
        info, pix = {}, []

        def elem(p):
            g, e = struct.unpack_from("<HH", data, p)
            if implicit or g == 0xFFFE:
                return g, e, struct.unpack_from("<I", data, p + 4)[0], p + 8
            if data[p + 4:p + 6] in _DCM_LONG:
                return g, e, struct.unpack_from("<I", data, p + 8)[0], p + 12
            return g, e, struct.unpack_from("<H", data, p + 6)[0], p + 8

        def walk(p, top, depth=0):
            if depth > 16:
                raise ValueError("nesting")
            while p + 8 <= len(data):
                g, e, ln, off = elem(p)
                if g == 0xFFFE and e in (0xE00D, 0xE0DD):           # item / sequence delimiter
                    return off
                if g == 0xFFFE and e == 0xE000:                     # item
                    p = walk(off, False, depth + 1) if ln == 0xFFFFFFFF else off + ln
                    continue
                if top and (g, e) == (0x7FE0, 0x10):
                    pix.append((off, ln))
                    return len(data)
                if ln == 0xFFFFFFFF:                                # sequence of undefined length
                    p = walk(off, False, depth + 1)
                    continue
                if top and (g, e) in want:
                    raw = data[off:off + ln]
                    info[want[(g, e)]] = int(raw.decode("ascii").strip("\0 ") or 1) if (g, e) == (0x28, 0x08) \
                        else struct.unpack_from("<H", raw)[0]
                p = off + ln
            return p

        walk(pos, True)
        if not pix or info.get("samples", 1) != 1 or info.get("frames", 1) != 1 or not info.get("rows") \
                or not info.get("cols"):
            return None
        out = {"rows": info["rows"], "cols": info["cols"]}
        if not pixels:
            return out
        import io
        import numpy as np
        off, ln = pix[0]
        if ln != 0xFFFFFFFF:
            if ts not in _DCM_NATIVE:
                return None
            bits = info.get("bits", 16)
            dt = {8: np.uint8, 16: np.int16 if info.get("signed") else np.uint16}.get(bits)
            if dt is None:
                return None
            n = out["rows"] * out["cols"]
            arr = np.frombuffer(data, dtype=dt, count=n, offset=off).reshape(out["rows"], out["cols"])
        else:
            if ts not in _DCM_PIL:
                return None
            frags, p, first = [], off, True
            while p + 8 <= len(data):
                g, e = struct.unpack_from("<HH", data, p)
                ln2 = struct.unpack_from("<I", data, p + 4)[0]
                if (g, e) == (0xFFFE, 0xE0DD):
                    break
                if (g, e) != (0xFFFE, 0xE000):
                    return None
                if not first:                                       # the first item is the basic offset table
                    frags.append(data[p + 8:p + 8 + ln2])
                first = False
                p += 8 + ln2
            from PIL import Image
            with Image.open(io.BytesIO(b"".join(frags))) as im:
                arr = np.asarray(im)
            if arr.shape[:2] != (out["rows"], out["cols"]) or arr.ndim != 2:
                return None
        out["array"] = arr.astype(float)
        return out
    except Exception:  # noqa: BLE001
        return None


def _env_copies(task_dir):
    """[(workspace-relative path, file)] for the files <task>/env/Dockerfile COPYs into /workspace (plain COPY / ADD of
    local paths; --from stages, URLs, archives and wildcards are skipped)."""
    env = _Path(task_dir) / "env"
    df = env / "Dockerfile"
    out = []
    try:
        lines = df.read_text(errors="replace").splitlines()
    except OSError:
        return out
    for line in lines:
        toks = line.split()
        if len(toks) < 3 or toks[0].upper() not in ("COPY", "ADD") or any(t.startswith("--from") for t in toks):
            continue
        toks = [t for t in toks[1:] if not t.startswith("--")]
        if len(toks) < 2 or toks[0].startswith("["):
            continue
        dst = toks[-1]
        if not dst.startswith("/workspace"):
            continue
        for src in toks[:-1]:
            if any(c in src for c in "*?[") or "://" in src or ".." in src.split("/"):
                continue
            f = (env / src).resolve()
            if env.resolve() not in f.parents and f != env.resolve():
                continue
            base = _key(dst)
            if f.is_dir():
                for q in sorted(f.rglob("*")):
                    if q.is_file():
                        rel = q.relative_to(f).as_posix()
                        out.append((rel if base == "." else f"{base}/{rel}", q))
            elif f.is_file():
                tgt = f"{base}/{f.name}" if dst.endswith("/") or len(toks) > 2 else base
                out.append((tgt[2:] if tgt.startswith("./") else tgt, f))
    return out


class _Dcm:
    """A pydicom dataset read from a DICOM material: .pixel_array is its image (img is None: not traceable)."""

    def __init__(self, img):
        self.img = img


class _Lam:
    def __init__(self, node):
        self.node = node


class _NS:
    """A module the solver wrote (DICOM tasks): its top-level names."""

    def __init__(self, env):
        self.env = env


# classes defined in the code (crops made in methods), their instances, bound methods,
# and contextlib.chdir(d) used as a context manager
class _Cls:
    def __init__(self, node, attrs):
        self.node, self.attrs = node, attrs


class _Obj:
    def __init__(self, cls, attrs=None):
        self.cls, self.attrs = cls, dict(attrs or {})


class _BM:
    def __init__(self, obj, func):
        self.obj, self.func = obj, func


class _ChDir:
    def __init__(self, path):
        self.path = path


# a coroutine (an async function called, not run yet: asyncio.run / await run it) and
# an argparse.ArgumentParser ({dest: value when the option is not given}; ok=False once a call is not modelled)
class _Coro:
    def __init__(self, func, args, kw):
        self.func, self.args, self.kw = func, args, kw


class _Parser:
    def __init__(self):
        self.values, self.ok = {}, True


# ------------------------------------------------------------------------------------------------ symbolic images
def _occlude(pieces, rect):
    """pieces with the part under rect (this image's px) removed (up to 4 sub-pieces each)."""
    out = []
    for src, s, d in pieces:
        il, it, ir, ib = max(d[0], rect[0]), max(d[1], rect[1]), min(d[2], rect[2]), min(d[3], rect[3])
        if ir <= il or ib <= it:
            out.append((src, s, d))
            continue
        fx = (s[2] - s[0]) / ((d[2] - d[0]) or 1)
        fy = (s[3] - s[1]) / ((d[3] - d[1]) or 1)
        for p in ((d[0], d[1], d[2], it), (d[0], ib, d[2], d[3]), (d[0], it, il, ib), (ir, it, d[2], ib)):
            if p[2] - p[0] > 0 and p[3] - p[1] > 0:
                out.append((src, (s[0] + (p[0] - d[0]) * fx, s[1] + (p[1] - d[1]) * fy,
                                  s[0] + (p[2] - d[0]) * fx, s[1] + (p[3] - d[1]) * fy), p))
    return out


class _Img:
    """pieces: [(source, box in source coords, box in this image px)]; size: (w, h) or None (then pieces must be [])."""

    def __init__(self, pieces, size):
        self.pieces, self.size = list(pieces), (tuple(size) if size else None)

    def crop(self, box):
        l, t, r, b = [float(v) for v in box]
        if r <= l or b <= t:
            return U
        out = []
        for src, s, d in self.pieces:
            il, it, ir, ib = max(d[0], l), max(d[1], t), min(d[2], r), min(d[3], b)
            if ir <= il or ib <= it:
                continue
            fx = (s[2] - s[0]) / ((d[2] - d[0]) or 1)
            fy = (s[3] - s[1]) / ((d[3] - d[1]) or 1)
            ns = (s[0] + (il - d[0]) * fx, s[1] + (it - d[1]) * fy, s[0] + (ir - d[0]) * fx, s[1] + (ib - d[1]) * fy)
            out.append((src, ns, (il - l, it - t, ir - l, ib - t)))
        return _Img(out, (r - l, b - t))

    def resize(self, size):
        try:
            size = (float(size[0]), float(size[1]))
        except (TypeError, ValueError, IndexError):
            return _Img([], None)                      # unknown geometry: nothing traceable any more
        if not self.size or size[0] <= 0 or size[1] <= 0:
            return _Img([], None)
        fx, fy = size[0] / (self.size[0] or 1), size[1] / (self.size[1] or 1)
        return _Img([(src, s, (d[0] * fx, d[1] * fy, d[2] * fx, d[3] * fy)) for src, s, d in self.pieces], size)

    def scaled(self, f):
        if not self.size or not isinstance(f, (int, float)) or f <= 0:
            return _Img([], None)
        return self.resize((self.size[0] * f, self.size[1] * f))

    def paste(self, other, at, occlude=True):
        """Paste another image at (x, y); the parts outside this canvas are not shown. Unknown inputs -> untraceable."""
        try:
            dx, dy = float(at[0]), float(at[1])
        except (TypeError, ValueError, IndexError):
            self.pieces, self.size = [], None
            return
        if not isinstance(other, _Img) or (other.pieces == [] and other.size is None) or not self.size:
            self.pieces, self.size = [], None
            return
        moved = _Img([(src, s, (d[0] + dx, d[1] + dy, d[2] + dx, d[3] + dy)) for src, s, d in other.pieces], None)
        clipped = _Img(moved.pieces, (1e12, 1e12)).crop((0, 0, self.size[0], self.size[1]))
        # the pasted image covers what lay underneath - an Image.new canvas
        # pasted over a source crop leaves no source there (before, the covered pieces stayed attributed)
        if other.size and occlude:            # (a paste with a mask lets parts of the canvas show through)
            self.pieces = _occlude(self.pieces, (dx, dy, dx + float(other.size[0]), dy + float(other.size[1])))
        if clipped is not U:
            self.pieces = self.pieces + clipped.pieces

    def copy(self):
        return _Img(self.pieces, self.size)

    def same(self, other):
        return isinstance(other, _Img) and self.size == other.size and self.pieces == other.pieces


class _Mod:
    def __init__(self, name):
        self.name = name


class _Enh:
    def __init__(self, img):
        self.img = img


class _Func:
    def __init__(self, node, genv=None):
        self.node, self.genv = node, genv          # genv: the defining module's globals (None: the running script's)


class _U:  # unknown value
    def __repr__(self):
        return "U"


U = _U()


class _Stop(Exception):
    """Interpretation budget exhausted."""


class _Ret(Exception):
    def __init__(self, v):
        self.v = v


class _Break(Exception):
    pass


class _Continue(Exception):
    pass


class _Unsure(Exception):
    """Control flow depends on an unknown value in a way that cannot be merged (break / return in an unknown branch)."""


_BUILTIN = {"range": range, "len": len, "int": int, "float": float, "round": round, "min": min, "max": max, "zip": zip,
            "enumerate": enumerate, "list": list, "tuple": tuple, "sorted": sorted, "str": str, "abs": abs, "sum": sum,
            "dict": dict, "reversed": reversed, "bool": bool}
_BUILTIN_DCM = {"divmod": divmod, "isinstance": None}   # DICOM tasks only (None entries: not modelled)
_BUILTIN_DCM = {k: v for k, v in _BUILTIN_DCM.items() if v is not None}
# Operations that keep geometry exactly (colour / dtype / container changes only).
_IDENT_MOD = ("Image.fromarray", "numpy.array", "numpy.asarray", "numpy.ascontiguousarray", "numpy.copy", "numpy.uint8",
              "numpy.float32", "numpy.float64", "cv2.cvtColor", "cv2.GaussianBlur", "cv2.medianBlur", "cv2.bilateralFilter",
              "ImageOps.grayscale", "ImageOps.autocontrast", "ImageOps.equalize", "ImageOps.invert", "ImageOps.posterize",
              "ImageOps.solarize", "ImageOps.colorize", "ImageFilter.", "Image.eval")
_IDENT_METH = ("convert", "copy", "filter", "point", "quantize", "getchannel", "astype", "enhance", "__array__",
               "remap_palette", "load")
_SAVE_METH = ("save", "savefig", "imsave", "imwrite", "tofile")
# DICOM tasks only: element-wise value maps that keep geometry (rescale / window / normalise before saving a PNG)
_IDENT_DCM = ("numpy.clip", "numpy.nan_to_num", "numpy.rint", "numpy.round", "numpy.around", "numpy.squeeze", "numpy.abs",
              "numpy.sqrt", "numpy.log1p", "numpy.uint16", "numpy.int16", "numpy.int32", "apply_voi_lut",
              "apply_modality_lut", "apply_windowing", "apply_rescale", "cv2.normalize", "cv2.equalizeHist",
              "cv2.convertScaleAbs", "exposure.rescale_intensity", "exposure.equalize_hist", "exposure.equalize_adapthist",
              "img_as_ubyte", "img_as_float")
_IDENT_DCM_METH = ("clip", "squeeze", "round")


def _dcm_only(img, run):
    """An image all of whose pieces come from DICOM materials (element-wise maps of it are modelled)."""
    return isinstance(img, _Img) and bool(img.pieces) and run.dicom and all(src in run.dicom_files() for src, _, _ in img.pieces)


def _assigned(nodes):
    """Names a block of statements may assign (for invalidating them when the block cannot be interpreted exactly)."""
    names = set()
    for node in nodes:
        for n in _ast.walk(node):
            if isinstance(n, _ast.Name) and isinstance(n.ctx, _ast.Store):
                names.add(n.id)
            elif isinstance(n, (_ast.FunctionDef, _ast.AsyncFunctionDef, _ast.ClassDef)):
                names.add(n.name)
            elif isinstance(n, (_ast.Import, _ast.ImportFrom)):
                names.update((a.asname or a.name).split(".")[0] for a in n.names)
    return names


def _opaque(x):
    """Values that are not plain data: unknown, images, modules, functions, method references."""
    return x is U or isinstance(x, (_Img, _Mod, _Func, _Enh, _Dcm, _Lam, _NS, _Cls, _Obj, _BM, _ChDir, _Coro, _Parser)) or (
        isinstance(x, tuple) and len(x) == 3 and x[0] == "meth")


def _touched(nodes):
    """Names whose object a block may change in place: method-call receivers, subscript / attribute store bases."""
    names = set()
    for node in nodes:
        for n in _ast.walk(node):
            if isinstance(n, _ast.Call) and isinstance(n.func, _ast.Attribute) and isinstance(n.func.value, _ast.Name):
                names.add(n.func.value.id)
            elif isinstance(n, (_ast.Subscript, _ast.Attribute)) and isinstance(n.ctx, (_ast.Store, _ast.Del)) \
                    and isinstance(n.value, _ast.Name):
                names.add(n.value.id)
    return names


def _small(v):
    return not isinstance(v, (int, float)) or abs(v) < 1e15


class _Interp:
    def __init__(self, run, k, cwd="/workspace", argv=None, here=None):
        self.run, self.k, self.writes, self.budget, self.depth = run, k, {}, BUDGET, 0
        self.env, self.cwd = {}, cwd
        self.argv, self.here, self.sys_path, self.importing = argv, here or {}, [], set()   # DICOM tasks only
        # coroutines made but not (yet) run here; noargs: the program got no command-line
        # arguments (the python tool), so argparse's parse_args() gives the defaults
        self.pending, self.noargs = [], False

    def tick(self):
        self.budget -= 1
        if self.budget < 0:
            raise _Stop

    # -- statements
    def block(self, body, env):
        for s in body:
            self.stmt(s, env)

    def stmt(self, s, env):
        self.tick()
        T = _ast
        try:
            if isinstance(s, T.Assign):
                v = self.ev(s.value, env)
                for t in s.targets:
                    self.bind(t, v, env)
            elif isinstance(s, T.AnnAssign):
                if s.value is not None:
                    self.bind(s.target, self.ev(s.value, env), env)
            elif isinstance(s, T.AugAssign):
                self.bind(s.target, self.binop(s.op, self.ev(_as_load(s.target), env), self.ev(s.value, env)), env)
            elif isinstance(s, T.Expr):
                self.ev(s.value, env)
            elif isinstance(s, T.For):
                self.for_loop(s, env)
            elif isinstance(s, T.While):
                if self.truth(self.ev(s.test, env)) is False:   # while False: the body never runs
                    self.block(s.orelse, env)
                else:
                    self.unknown_block(s.body + s.orelse, env)
            elif isinstance(s, T.If):
                self.if_stmt(s, env)
            elif isinstance(s, T.With):
                saved = self.cwd
                for it in s.items:
                    v = self.ev(it.context_expr, env)
                    if isinstance(v, _ChDir):              # with contextlib.chdir(d): the body runs in d
                        self.chdir(v.path)
                    if it.optional_vars is not None:
                        self.bind(it.optional_vars, v, env)
                try:
                    self.block(s.body, env)
                finally:
                    self.cwd = saved
            elif isinstance(s, T.Try):
                # an exception may leave the try body anywhere: what it assigns or writes is only known if it runs through
                self.block(s.body, env)
                self.block(s.orelse, env)
                for h in s.handlers:
                    self.unknown_block(h.body, env)
                self.block(s.finalbody, env)
            elif isinstance(s, (T.FunctionDef, T.AsyncFunctionDef)):
                env[s.name] = _Func(s, self.env) if self.run.dicom else _Func(s)
            elif isinstance(s, T.Return):
                raise _Ret(self.ev(s.value, env) if s.value is not None else None)
            elif isinstance(s, T.Break):
                raise _Break
            elif isinstance(s, T.Continue):
                raise _Continue
            elif isinstance(s, T.Import):
                for a in s.names:
                    ns = self.user_module(a.name) if self.run.dicom and "." not in a.name else None
                    if ns is not None:
                        env[a.asname or a.name] = ns
                    elif a.asname:
                        env[a.asname] = _Mod(a.name)
                    else:
                        env[a.name.split(".")[0]] = _Mod(a.name.split(".")[0])
            elif isinstance(s, T.ImportFrom):
                ns = self.user_module(s.module) if self.run.dicom and s.module and "." not in s.module and not s.level else None
                for a in s.names:
                    if ns is not None:
                        if a.name == "*":
                            env.update({k: v for k, v in ns.env.items() if not k.startswith("_")})
                        else:
                            env[a.asname or a.name] = ns.env.get(a.name, U)
                    else:
                        env[a.asname or a.name] = _Mod(a.name if s.module in ("PIL",) else f"{s.module}.{a.name}")
            elif isinstance(s, T.Raise):
                raise _Unsure                      # control leaves the block: what follows is not reached
            elif isinstance(s, T.Delete):
                for t in s.targets:
                    base = t.value if isinstance(t, (T.Subscript, T.Attribute)) else t
                    if isinstance(base, T.Name):
                        env[base.id] = U
            elif isinstance(s, (T.Pass, T.Assert, T.Global, T.Nonlocal)):
                pass
            elif isinstance(s, T.ClassDef) and not (s.bases or s.keywords or s.decorator_list):
                self.class_def(s, env)
            elif hasattr(T, "Match") and isinstance(s, T.Match):
                self.match_stmt(s, env)
            else:                                   # other classes, async ...: not modelled
                self.unknown_block([s], env)
        except (_Stop, _Ret, _Break, _Continue, _Unsure):
            raise
        except RecursionError:
            raise _Stop
        except Exception:  # noqa: BLE001 - an unmodelled statement: whatever it assigns becomes unknown
            for name in _assigned([s]):
                env[name] = U
            self.unknown_writes([s], env)

    def user_module(self, name):
        """The solver's own module `name` (DICOM tasks): interpreted once per import into a namespace; None if no such
        script is known (then it is treated as a library module, as before)."""
        if name in self.importing or self.depth > 6:
            return None
        code = None
        for d in [self.cwd] + self.sys_path[::-1] + ["/workspace"]:
            rel = _key(f"{str(d).rstrip('/')}/{name}.py", self.cwd)
            code = self.here.get(rel) if rel in self.here else self.run.script(rel, self.k)
            if code:
                break
        if not code or len(code) > 400_000:
            return None
        try:
            tree = _ast.parse(code)
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            return None
        sub = _Interp(self.run, self.k, self.cwd, None, self.here)
        sub.writes, sub.budget, sub.depth, sub.sys_path = self.writes, self.budget, self.depth + 1, self.sys_path
        sub.importing = self.importing | {name}
        sub.env["__name__"] = name
        try:
            sub.block(tree.body, sub.env)
        except (_Stop, RecursionError, _Unsure):
            sub.unknown_writes(tree.body, sub.env)
        except (_Ret, _Break, _Continue):
            pass
        sub.flush_pending(sub.env)
        self.budget = sub.budget
        return _NS(sub.env)

    def class_def(self, s, env):
        """a plain class (no bases, keywords or decorators): its methods and class-level
        constants; anything else in its body leaves the class unknown (as before)."""
        attrs, cenv = {}, dict(env)
        for x in s.body:
            if isinstance(x, _ast.FunctionDef) and not x.decorator_list:
                attrs[x.name] = _Func(x, self.env) if self.run.dicom else _Func(x)
            elif isinstance(x, _ast.Assign) and all(isinstance(t, _ast.Name) for t in x.targets):
                v = self.ev(x.value, cenv)
                for t in x.targets:
                    attrs[t.id] = cenv[t.id] = v
            elif isinstance(x, _ast.Pass) or isinstance(x, _ast.Expr) and isinstance(x.value, _ast.Constant):
                pass
            else:
                return self.unknown_block([s], env)
        env[s.name] = _Cls(s, attrs)

    def match_stmt(self, s, env):
        """match on a known value with literal / wildcard cases; else unknown."""
        T = _ast
        v = self.ev(s.subject, env)
        if _opaque(v):
            return self.unknown_block([s], env)
        for c in s.cases:
            p = c.pattern
            if c.guard is not None:
                return self.unknown_block([s], env)
            if isinstance(p, T.MatchAs) and p.pattern is None and p.name is None:
                hit = True
            elif isinstance(p, T.MatchValue) and isinstance(p.value, T.Constant):
                hit = v == p.value.value
            elif isinstance(p, T.MatchSingleton):
                hit = v is p.value
            else:
                return self.unknown_block([s], env)
            if hit:
                return self.block(c.body, env)
        return None

    def chdir(self, d):
        """Later relative paths start in d (os.chdir / contextlib.chdir); unknown: untraceable."""
        if isinstance(d, str):
            t = _key(d, self.cwd)
            self.cwd = t if t.startswith("/") else _pp.normpath("/workspace/" + t)
        else:
            self.cwd = _W                          # unknown: what it writes / reads there is untraceable
            self.writes["\0any"] = None

    def unknown_block(self, body, env):
        """A block that may run any number of times (or not at all): its names, the objects it calls methods on or
        stores into (in-place changes), and its image writes become unknown."""
        for name in _assigned(body) | _touched(body):
            env[name] = U
        self.unknown_writes(body, env)

    def unknown_writes(self, body, env):
        """Image files that save-like calls inside code we could not interpret exactly may have written become
        untraceable; if such a call's path is not a literal, mark the step as having written unnamed files."""
        for call in (x for b in body for x in _ast.walk(b) if isinstance(x, _ast.Call)):
            fn = call.func
            name = fn.attr if isinstance(fn, _ast.Attribute) else fn.id if isinstance(fn, _ast.Name) else ""
            if name not in _SAVE_METH + ("copy", "copyfile", "copy2", "move", "rename", "replace", "write", "open"):
                continue
            if name == "open" and not any(isinstance(a, _ast.Constant) and isinstance(a.value, str) and a.value[:1] in "wa"
                                          for a in call.args[1:2] + [k.value for k in call.keywords if k.arg == "mode"]):
                continue
            literal = False
            for a in list(call.args) + [k.value for k in call.keywords]:
                if isinstance(a, _ast.Constant) and isinstance(a.value, str) and _IMG.search(a.value.strip()):
                    self.writes[_key(a.value, self.cwd)] = None
                    literal = True
            if not literal and name in _SAVE_METH + ("copy", "copyfile", "copy2", "move", "rename", "replace"):
                self.writes["\0any"] = None   # this step may have written images we could not name

    def for_loop(self, s, env):
        it = self.ev(s.iter, env)
        if it is U or isinstance(it, (_Img, _Mod, _Func)) or not isinstance(
                it, (list, tuple, range, dict, str, zip, enumerate, set, type({}.items()), type({}.keys()),
                     type({}.values()), reversed)):
            return self.unknown_block(s.body + s.orelse, env)
        items = list(it)[:MAX_LOOP + 1] if not isinstance(it, range) or len(it) <= MAX_LOOP + 1 else list(it[:MAX_LOOP + 1])
        if len(items) > MAX_LOOP:
            return self.unknown_block(s.body + s.orelse, env)
        try:
            for item in items:
                self.bind(s.target, item, env)
                try:
                    self.block(s.body, env)
                except _Continue:
                    continue
                except _Break:
                    return
            self.block(s.orelse, env)
        except _Unsure:
            self.unknown_block(s.body + s.orelse, env)

    def if_stmt(self, s, env):
        t = self.truth(self.ev(s.test, env))
        if t is not U:
            return self.block(s.body if t else s.orelse, env)
        # unknown test: interpret both branches separately and keep only what they agree on
        envs, writes = [], []
        for body in (s.body, s.orelse):
            e, saved = {k: _clone(v) for k, v in env.items()}, self.writes
            self.writes = dict(saved)
            try:
                self.block(body, e)
            except (_Ret, _Break, _Continue):
                self.writes = saved
                raise _Unsure
            envs.append(e)
            writes.append(self.writes)
            self.writes = saved
        a, b = envs
        for name in set(a) | set(b):
            va, vb = a.get(name, U), b.get(name, U)
            env[name] = va if (va is vb or (isinstance(va, _Img) and va.same(vb))
                               or (type(va) is type(vb) and isinstance(va, (int, float, str, bool, type(None), tuple))
                                   and va == vb)) else U
        wa, wb = writes
        for path in set(wa) | set(wb):
            x, y = wa.get(path), wb.get(path)
            # kept only if both branches leave the same traced image; otherwise (written in one branch only, or
            # differently) the file is untraceable
            self.writes[path] = x if isinstance(x, _Img) and x.same(y) else None

    def truth(self, v):
        if _opaque(v):
            return U
        try:
            return bool(v)
        except Exception:  # noqa: BLE001
            return U

    def bind(self, t, v, env):
        if isinstance(t, _ast.Name):
            env[t.id] = v
        elif isinstance(t, (_ast.Tuple, _ast.List)):
            try:
                vals = list(v) if not isinstance(v, (_U, _Img, _Mod, str)) else None
            except TypeError:
                vals = None
            if vals is None or len(vals) != len(t.elts):
                vals = [U] * len(t.elts)
            for e, x in zip(t.elts, vals):
                self.bind(e, x, env)
        elif isinstance(t, _ast.Subscript):
            base = self.ev(t.value, env)
            key = self.ev(t.slice, env)
            if isinstance(base, (dict, list)) and key is not U and not isinstance(key, (_Img, _Mod, list, dict, slice)):
                try:
                    base[key] = v
                except Exception:  # noqa: BLE001
                    pass
            elif isinstance(base, _Img):
                pass                                    # pixels edited in place (a[mask] = 255): geometry unchanged
            elif isinstance(t.value, _ast.Name) and t.value.id in env:
                env[t.value.id] = U                     # a container modified under an unknown key
        elif isinstance(t, _ast.Attribute):
            o = self.ev(t.value, env) if isinstance(t.value, (_ast.Name, _ast.Attribute)) else U
            if isinstance(o, _Obj):
                o.attrs[t.attr] = v                       # self.im = ...
            elif isinstance(t.value, _ast.Name) and isinstance(env.get(t.value.id), (_Img, _Cls)):
                env[t.value.id] = U
        elif isinstance(t, _ast.Starred):
            self.bind(t.value, U, env)

    # -- expressions
    def binop(self, op, a, b):
        T = _ast
        if self.run.dicom and isinstance(op, (T.Add, T.Sub, T.Mult, T.Div)):
            for img, other in ((a, b), (b, a)):
                if _dcm_only(img, self.run) and (other is U or (isinstance(other, (int, float)) and not isinstance(other, bool))):
                    return img.copy()               # rescale / window: same geometry, values checked against the pixels
        if _opaque(a) or _opaque(b):
            return U
        if isinstance(op, T.Div) and isinstance(a, str) and isinstance(b, str):
            return a.rstrip("/") + "/" + b
        if isinstance(op, T.Pow) and (not isinstance(b, (int, float)) or abs(b) > 64 or not _small(a)):
            return U
        if isinstance(op, T.Mult) and isinstance(a, (str, list, tuple)) and isinstance(b, int) and len(a) * max(b, 0) > MAX_STR:
            return U
        if isinstance(op, T.Mult) and isinstance(b, (str, list, tuple)) and isinstance(a, int) and len(b) * max(a, 0) > MAX_STR:
            return U
        ops = {T.Add: lambda: a + b, T.Sub: lambda: a - b, T.Mult: lambda: a * b, T.Div: lambda: a / b,
               T.FloorDiv: lambda: a // b, T.Mod: lambda: a % b, T.Pow: lambda: a ** b}
        f = ops.get(type(op))
        try:
            r = f() if f else U
        except Exception:  # noqa: BLE001
            return U
        return r if _small(r) and not (isinstance(r, (str, list, tuple)) and len(r) > MAX_STR) else U

    def ev(self, n, env):
        self.tick()
        T = _ast
        if isinstance(n, T.Constant):
            return n.value
        if isinstance(n, T.Name):
            if n.id in env:
                return env[n.id]
            if n.id in _BUILTIN:
                return _BUILTIN[n.id]
            if n.id in _BUILTIN_DCM and self.run.dicom:
                return _BUILTIN_DCM[n.id]
            return U
        if isinstance(n, (T.Tuple, T.List)):
            if any(isinstance(e, T.Starred) for e in n.elts):
                return U
            vals = [self.ev(e, env) for e in n.elts]
            return tuple(vals) if isinstance(n, T.Tuple) else vals
        if isinstance(n, T.Dict):
            d = {}
            for k, v in zip(n.keys, n.values):
                kk = self.ev(k, env) if k is not None else U
                if kk is U or isinstance(kk, (list, dict, _Img, _Mod)):
                    return U
                d[kk] = self.ev(v, env)
            return d
        if isinstance(n, T.JoinedStr):
            parts = []
            for v in n.values:
                x = self.ev(v.value, env) if isinstance(v, T.FormattedValue) else self.ev(v, env)
                if x is U or isinstance(x, (_Img, _Mod, _Func)):
                    return U
                if isinstance(v, T.FormattedValue) and v.format_spec is not None:
                    spec = self.ev(v.format_spec, env)
                    if not isinstance(spec, str) or any(int(w) > 200 for w in _re.findall(r"\d+", spec)):
                        return U
                    try:
                        x = format(x, spec)
                    except Exception:  # noqa: BLE001
                        return U
                elif isinstance(v, T.FormattedValue) and v.conversion == ord("r"):
                    x = repr(x)
                parts.append(str(x))
            s = "".join(parts)
            return s if len(s) <= MAX_STR else U
        if isinstance(n, T.BinOp):
            return self.binop(n.op, self.ev(n.left, env), self.ev(n.right, env))
        if isinstance(n, T.UnaryOp):
            a = self.ev(n.operand, env)
            if a is U or isinstance(a, (_Img, _Mod, _Func)):
                return U
            try:
                return {T.USub: lambda: -a, T.UAdd: lambda: +a, T.Not: lambda: not a}.get(type(n.op), lambda: U)()
            except Exception:  # noqa: BLE001
                return U
        if isinstance(n, T.Compare):
            left = self.ev(n.left, env)
            for op, right_node in zip(n.ops, n.comparators):
                right = self.ev(right_node, env)
                if any(x is U or isinstance(x, (_Img, _Mod, _Func)) for x in (left, right)):
                    return U
                try:
                    ok = {T.Eq: lambda: left == right, T.NotEq: lambda: left != right, T.Lt: lambda: left < right,
                          T.LtE: lambda: left <= right, T.Gt: lambda: left > right, T.GtE: lambda: left >= right,
                          T.In: lambda: left in right, T.NotIn: lambda: left not in right,
                          T.Is: lambda: left is right, T.IsNot: lambda: left is not right}[type(op)]()
                except Exception:  # noqa: BLE001
                    return U
                if not ok:
                    return False
                left = right
            return True
        if isinstance(n, T.BoolOp):
            val = None
            for v in n.values:
                val = self.ev(v, env)
                x = self.truth(val)
                if x is U:
                    return U
                if isinstance(n.op, T.And) and not x:
                    return val
                if isinstance(n.op, T.Or) and x:
                    return val
            return val
        if isinstance(n, T.Lambda):                  # every task
            lam = _Lam(n)
            lam.env = env                            # the names it reads, as they are when it is called
            return lam
        if isinstance(n, T.NamedExpr):
            v = self.ev(n.value, env)
            self.bind(n.target, v, env)
            return v
        if isinstance(n, T.IfExp):
            t = self.truth(self.ev(n.test, env))
            return U if t is U else self.ev(n.body if t else n.orelse, env)
        if isinstance(n, T.Attribute):
            base = self.ev(n.value, env)
            if isinstance(base, _Mod):
                if base.name == "sys" and n.attr == "argv" and self.argv is not None and self.run.dicom:
                    return list(self.argv)
                return _Mod(f"{base.name}.{n.attr}")
            if isinstance(base, _NS):
                return base.env.get(n.attr, U)
            if isinstance(base, _Obj):                   # instance attributes, methods
                if n.attr in base.attrs:
                    return base.attrs[n.attr]
                v = base.cls.attrs.get(n.attr, U)
                return _BM(base, v) if isinstance(v, _Func) else v
            if isinstance(base, _Cls):
                return base.attrs.get(n.attr, U)
            if isinstance(base, _Dcm):
                return base.img.copy() if n.attr == "pixel_array" and isinstance(base.img, _Img) else U
            if isinstance(base, _Img):
                if n.attr in ("width", "height", "size", "shape"):
                    if not base.size:
                        return U
                    w, h = base.size
                    return {"width": w, "height": h, "size": (w, h), "shape": (h, w)}[n.attr]
                return ("meth", base, n.attr)
            if isinstance(base, str) and n.attr in ("name", "stem", "suffix", "parent"):
                return {"name": _pp.basename(base), "stem": _pp.splitext(_pp.basename(base))[0],
                        "suffix": _pp.splitext(base)[1], "parent": _pp.dirname(base)}[n.attr]
            return ("meth", base, n.attr)            # base may be U: a later .save(path) on it still marks the path
        if isinstance(n, T.Subscript):
            base = self.ev(n.value, env)
            if isinstance(base, _Img):
                return self.np_slice(base, n.slice, env)
            key = self.ev(n.slice, env)
            if _opaque(base) or _opaque(key):
                return U
            try:
                return base[key]
            except Exception:  # noqa: BLE001
                return U
        if isinstance(n, T.Slice):
            lo = self.ev(n.lower, env) if n.lower is not None else None
            hi = self.ev(n.upper, env) if n.upper is not None else None
            st = self.ev(n.step, env) if n.step is not None else None
            if any(x is U for x in (lo, hi, st)):
                return U
            return slice(lo, hi, st)
        if isinstance(n, T.Call):
            return self.call(n, env)
        if isinstance(n, T.Await):                   # await coro() runs it here
            v = self.ev(n.value, env)
            return self.run_coro(v) if isinstance(v, _Coro) else U
        if isinstance(n, (T.ListComp, T.GeneratorExp, T.SetComp)):
            out = self.comp(n.generators, lambda e: [self.ev(n.elt, e)], dict(env))
            if out is U:
                return U
            if isinstance(n, T.SetComp):
                try:
                    return set(out)
                except TypeError:
                    return U
            return out
        if isinstance(n, T.DictComp):
            pairs = self.comp(n.generators, lambda e: [(self.ev(n.key, e), self.ev(n.value, e))], dict(env))
            if pairs is U or any(k is U or isinstance(k, (list, dict, _Img, _Mod)) for k, _ in pairs):
                return U
            return dict(pairs)
        return U

    def comp(self, gens, make, env, depth=0, count=None):
        """Elements of a comprehension; U when an iterable or a condition is unknown, or too many elements."""
        count = count if count is not None else [0]
        if depth == len(gens):
            count[0] += 1
            return make(env) if count[0] <= MAX_ELEMS else U
        g = gens[depth]
        it = self.ev(g.iter, env)
        if it is U or isinstance(it, (_Img, _Mod, _Func)) or not isinstance(
                it, (list, tuple, range, dict, str, zip, enumerate, set, type({}.items()), type({}.keys()), type({}.values()))):
            return U
        out = []
        for i, item in enumerate(it):
            if i >= MAX_LOOP:
                return U
            self.bind(g.target, item, env)
            conds = [self.truth(self.ev(c, env)) for c in g.ifs]
            if any(c is U for c in conds):
                return U
            if not all(conds):
                continue
            sub = self.comp(gens, make, env, depth + 1, count)
            if sub is U:
                return U
            out.extend(sub)
        return out

    def np_slice(self, img, sl, env):
        parts = list(sl.elts) if isinstance(sl, _ast.Tuple) else [sl]
        if len(parts) > 3:
            return U
        ys = self.ev(parts[0], env) if parts else slice(None, None)
        xs = self.ev(parts[1], env) if len(parts) > 1 else slice(None, None)
        if len(parts) == 3:
            ch = self.ev(parts[2], env)                      # a channel index / slice keeps geometry
            if ch is U or isinstance(ch, (_Img, _Mod)):
                return U
        if not isinstance(ys, slice) or not isinstance(xs, slice) or not img.size:
            return U
        if any(s.step not in (None, 1) for s in (ys, xs)):
            return U                                         # flips / strides are not plain crops
        w, h = img.size

        def rng(s, n):
            lo = 0 if s.start is None else s.start
            hi = n if s.stop is None else s.stop
            if not isinstance(lo, (int, float)) or not isinstance(hi, (int, float)):
                return None
            lo, hi = (lo + n if lo < 0 else lo), (hi + n if hi < 0 else hi)
            return max(0, min(n, lo)), max(0, min(n, hi))

        ry, rx = rng(ys, h), rng(xs, w)
        if ry is None or rx is None:
            return U
        return img.crop((rx[0], ry[0], rx[1], ry[1]))

    def open(self, path):
        if not isinstance(path, str):
            return U
        rel = _key(path, self.cwd)
        if rel in self.writes:
            v = self.writes[rel]
            return v.copy() if isinstance(v, _Img) else U
        img = self.run.provenance(rel, self.k)
        return img.copy() if isinstance(img, _Img) else U

    def save(self, img, path):
        if isinstance(path, str) and _IMG.search(path.strip()):
            self.writes[_key(path, self.cwd)] = img.copy() if isinstance(img, _Img) and img.size else None
        elif path is U:
            self.writes["\0any"] = None

    def call(self, n, env):
        if any(isinstance(a, _ast.Starred) for a in n.args) or any(k.arg is None for k in n.keywords):
            f = self.ev(n.func, env)
            if isinstance(f, tuple) and len(f) == 3 and f[0] == "meth" and f[2] in _SAVE_METH:
                self.writes["\0any"] = None
            return U
        f = self.ev(n.func, env)
        args = [self.ev(a, env) for a in n.args]
        kw = {k.arg: self.ev(k.value, env) for k in n.keywords}
        if isinstance(f, _Mod):
            name = f.name
            if self.run.dicom and (name.endswith("dcmread") or name.endswith("read_file")) and "pydicom" in name or \
                    self.run.dicom and name in ("dicom.read_file", "dcmread"):
                path = args[0] if args else kw.get("fp", U)
                if not isinstance(path, str):
                    return _Dcm(None)
                return _Dcm(self.run.provenance(_key(path, self.cwd), self.k, dicom=True))
            if self.run.dicom and args and _dcm_only(args[0], self.run) and any(name.endswith(x) for x in _IDENT_DCM):
                return args[0].copy()
            if self.run.dicom and name in ("sys.path.insert", "sys.path.append"):
                d = args[-1] if args else U
                if isinstance(d, str):
                    self.sys_path.append(d)
                return None
            if self.run.dicom and any(name.endswith(x) for x in ("numpy.stack", "numpy.array", "numpy.asarray")) and args \
                    and isinstance(args[0], list) and args[0] and all(_dcm_only(x, self.run) for x in args[0]) \
                    and len({x.size for x in args[0]}) == 1 and not kw.get("axis"):
                return [x.copy() for x in args[0]]     # a stack of slices: indexing / iterating gives the slices
            if (name.endswith("Image.open") or name.endswith("cv2.imread") or name == "imread" or name.endswith(".imread")
                    or name.endswith("io.imread")):
                return self.open(args[0] if args else kw.get("fp", kw.get("filename", kw.get("fname", kw.get("uri", U)))))
            if name.endswith("cv2.imwrite"):
                self.save(args[1] if len(args) > 1 else kw.get("img", U), args[0] if args else kw.get("filename", U))
                return True
            if name.endswith("os.chdir"):                # later relative paths start there
                self.chdir(args[0] if args else kw.get("path", U))
                return None
            if name.endswith("contextlib.chdir"):        # see stmt With
                return _ChDir(args[0] if args else kw.get("path", U))
            # asyncio.run(coro()) runs the coroutine; argparse parsers (see _Parser)
            if name.endswith("asyncio.run") and len(args) == 1 and isinstance(args[0], _Coro):
                return self.run_coro(args[0])
            if name.endswith("argparse.ArgumentParser"):
                return _Parser()
            if name.endswith("os.getcwd") or name.endswith("Path.cwd"):
                c = str(self.cwd)
                if _W in c:
                    return U
                t = _key(c)
                return t if t.startswith("/") else "/workspace" if t in ("", ".") else "/workspace/" + t
            if name.endswith(".imsave") or name.endswith(".imwrite"):
                self.save(args[1] if len(args) > 1 else kw.get("arr", kw.get("im", U)),
                          args[0] if args else kw.get("fname", kw.get("uri", U)))
                return None
            if name.endswith(".savefig"):
                self.save(None, args[0] if args else kw.get("fname", U))
                return None
            if name.endswith("Image.new"):
                size = args[1] if len(args) > 1 else kw.get("size")
                try:
                    return _Img([], (float(size[0]), float(size[1])))
                except Exception:  # noqa: BLE001
                    return U
            if name.endswith("cv2.resize"):
                img = args[0] if args else U
                if not isinstance(img, _Img):
                    return U
                dsize = args[1] if len(args) > 1 else kw.get("dsize")
                if isinstance(dsize, (tuple, list)) and len(dsize) == 2 and all(isinstance(x, (int, float)) for x in dsize) \
                        and dsize[0] and dsize[1]:
                    return img.resize(dsize)
                fx, fy = kw.get("fx", U), kw.get("fy", U)
                if isinstance(fx, (int, float)) and isinstance(fy, (int, float)) and img.size:
                    return img.resize((img.size[0] * fx, img.size[1] * fy))
                return _Img([], None)
            if name.endswith("ImageEnhance") or ".ImageEnhance." in name or name.startswith("ImageEnhance."):
                return _Enh(args[0]) if args and isinstance(args[0], _Img) else U
            if name.endswith("os.path.join"):
                return "/".join(str(a).rstrip("/") for a in args) if args and all(isinstance(a, str) for a in args) else U
            if name.endswith("glob.glob") or name.endswith("glob.iglob"):
                return self.run.glob(args[0], self.k, self.writes, self.cwd) if args and isinstance(args[0], str) else U
            if name.endswith("os.listdir"):
                d = args[0] if args else "."
                return self.run.listdir(d, self.k, self.writes, self.cwd) if isinstance(d, str) else U
            if name.endswith("pathlib.Path") or name.endswith("pathlib.PurePath") or name == "Path":
                return "/".join(str(a) for a in args) if args and all(isinstance(a, str) for a in args) else U
            if name.endswith("os.path.basename"):
                return _pp.basename(args[0]) if args and isinstance(args[0], str) else U
            if name.endswith("os.path.dirname"):
                return _pp.dirname(args[0]) if args and isinstance(args[0], str) else U
            if name.endswith("shutil.copy") or name.endswith("shutil.copyfile") or name.endswith("shutil.copy2") \
                    or name.endswith("shutil.move") or name.endswith("os.rename") or name.endswith("os.replace"):
                if len(args) >= 2 and isinstance(args[0], str) and isinstance(args[1], str) and _IMG.search(args[1]):
                    src = self.open(args[0])
                    self.save(src, args[1])
                elif len(args) >= 2 and args[1] is U:
                    self.writes["\0any"] = None
                return None
            if any(name.endswith(x) or x in name for x in _IDENT_MOD):
                return args[0].copy() if args and isinstance(args[0], _Img) else U
            return U
        if isinstance(f, _Func) and isinstance(f.node, _ast.AsyncFunctionDef):
            # calling an async function makes a coroutine; it runs when asyncio.run or
            # await runs it. Tradeoff: one handed to anything else (gather, create_task ...) is not followed - what it
            # writes becomes untraceable (flush_pending); an async generator is not modelled
            if any(isinstance(x, (_ast.Yield, _ast.YieldFrom)) for x in _ast.walk(f.node)):
                self.unknown_writes(f.node.body, env)
                return U
            co = _Coro(f, args, kw)
            self.pending.append(co)
            return co
        if isinstance(f, _Func):
            if self.depth > 6:
                return U
            return self.call_func(f, args, kw)
        # instances of plain classes, their methods, lambdas
        if isinstance(f, (_Cls, _BM, _Lam)):
            if self.depth > 6:
                return U
            if isinstance(f, _Lam):
                return self.call_func(_Func(f.node, getattr(f, "env", None)), args, kw)
            if isinstance(f, _BM):
                return self.call_func(f.func, [f.obj] + args, kw)
            obj = _Obj(f)
            init = f.attrs.get("__init__")
            if isinstance(init, _Func):
                if self.call_func(init, [obj] + args, kw) is U:
                    return U
            elif args or kw:
                return U
            return obj
        if isinstance(f, tuple) and len(f) == 3 and f[0] == "meth":
            _, obj, m = f
            if isinstance(obj, _Parser):
                return self.argparse(obj, m, args, kw)
            if m in _SAVE_METH and not isinstance(obj, (_Img, str)):
                # saving something not modelled (a figure, an unknown array/image): the file can no longer be traced
                self.save(None, args[0] if args else kw.get("fp", kw.get("fname", U)))
                return None
            if isinstance(obj, _Img):
                if m == "crop":
                    box = args[0] if args else kw.get("box")
                    if box is None:
                        return obj.copy()
                    try:
                        return obj.crop(tuple(float(v) for v in box))
                    except Exception:  # noqa: BLE001
                        return U
                if m == "resize":
                    return obj.resize(args[0] if args else kw.get("size"))
                if m == "reduce":
                    f_ = args[0] if args else kw.get("factor")
                    return obj.scaled(1.0 / f_) if isinstance(f_, int) and f_ > 0 else U
                if m == "thumbnail":
                    sz = args[0] if args else kw.get("size")
                    try:
                        f_ = min(float(sz[0]) / obj.size[0], float(sz[1]) / obj.size[1], 1.0)
                        new = obj.scaled(f_)
                    except Exception:  # noqa: BLE001
                        new = _Img([], None)
                    obj.pieces, obj.size = new.pieces, new.size
                    return None
                if m == "paste":
                    src = args[0] if args else kw.get("im")
                    at = args[1] if len(args) > 1 else kw.get("box", (0, 0))
                    if isinstance(at, (tuple, list)) and len(at) == 4:
                        at = at[:2]
                    mask = args[2] if len(args) > 2 else kw.get("mask")
                    obj.paste(src, at, occlude=mask is None)
                    return None
                if m == "save":
                    self.save(obj, args[0] if args else kw.get("fp", U))
                    return None
                if m in _IDENT_METH:
                    return obj.copy()
                if m in _IDENT_DCM_METH and _dcm_only(obj, self.run):
                    return obj.copy()
                return U                                   # rotate, transpose, transform ...: geometry unknown
            if isinstance(obj, _Enh):
                return obj.img.copy() if m == "enhance" else U
            if isinstance(obj, dict) and m in ("items", "keys", "values", "get"):
                if m == "get":
                    return obj.get(args[0], args[1] if len(args) > 1 else None) if args and args[0] is not U else U
                return list(getattr(obj, m)())
            if isinstance(obj, list) and m in ("append", "extend"):
                try:
                    getattr(obj, m)(*args)
                except Exception:  # noqa: BLE001
                    pass
                return None
            if self.run.dicom and isinstance(obj, list) and obj and all(isinstance(x, _Img) for x in obj):
                # a stack of DICOM slices (np.stack): numpy methods do not change it; astype / copy keep the slices
                if m in ("astype", "copy"):
                    return [x.copy() for x in obj]
                if m in ("min", "max", "mean", "std", "sum", "ptp", "var", "argmax", "argmin", "nonzero", "any", "all",
                         "tolist", "flatten", "ravel", "reshape", "transpose"):
                    return U
            if isinstance(obj, (list, dict, set)) and isinstance(n.func, _ast.Attribute) \
                    and isinstance(n.func.value, _ast.Name):
                env[n.func.value.id] = U          # pop / insert / sort / update / ...: contents no longer known
                return U
            if isinstance(obj, str) and m == "with_suffix":
                return _pp.splitext(obj)[0] + args[0] if args and isinstance(args[0], str) else U
            if isinstance(obj, str) and m in ("glob", "rglob"):
                return self.run.glob(obj.rstrip("/") + "/" + (args[0] if args and isinstance(args[0], str) else "*"),
                                     self.k, self.writes, self.cwd)
            if isinstance(obj, str) and m in ("format", "join", "replace", "lower", "upper", "strip", "split", "rstrip",
                                              "lstrip", "zfill", "endswith", "startswith"):
                try:
                    if any(a is U for a in args) or any(v is U for v in kw.values()):
                        return U
                    if m == "join" and (not isinstance(args[0], (list, tuple)) or any(not isinstance(x, str) for x in args[0])):
                        return U
                    if m == "zfill" and (not args or not isinstance(args[0], int) or args[0] > 200):
                        return U
                    r = getattr(obj, m)(*args, **kw)
                    return r if not isinstance(r, str) or len(r) <= MAX_STR else U
                except Exception:  # noqa: BLE001
                    return U
            return U
        if callable(f) and f is sorted and self.run.dicom and len(args) == 1 and kw and set(kw) <= {"key", "reverse"} \
                and isinstance(args[0], (list, tuple)) and len(args[0]) <= MAX_ELEMS and kw.get("reverse", False) in (True, False):
            key = kw.get("key")
            try:
                if key is None:
                    return sorted(args[0], reverse=kw.get("reverse", False))
                if not isinstance(key, _Lam):
                    return U
                keys = [self.call_lambda(key, x) for x in args[0]]
                if any(_opaque(k) or k is None for k in keys):
                    return U
                order = sorted(range(len(keys)), key=lambda i: keys[i], reverse=kw.get("reverse", False))
                return [args[0][i] for i in order]
            except Exception:  # noqa: BLE001
                return U
        if callable(f) and (f in _BUILTIN.values() or (self.run.dicom and f in _BUILTIN_DCM.values())):
            if any(a is U or isinstance(a, (_Img, _Mod, _Func)) for a in args) or kw:
                return U
            try:
                if f is range:
                    r = range(*args)
                    return r if len(r) <= 10 ** 6 else U
                if f in (list, tuple, sorted, sum, min, max, dict) and args and hasattr(args[0], "__len__") \
                        and len(args[0]) > MAX_ELEMS:
                    return U
                r = f(*args)
                if isinstance(r, (zip, enumerate, reversed, map)):
                    r = list(r)
                    if len(r) > MAX_ELEMS:
                        return U
                return r if _small(r) else U
            except Exception:  # noqa: BLE001
                return U
        return U

    def run_coro(self, co):
        """asyncio.run(co) / await co: the async function's body runs now."""
        if not any(c is co for c in self.pending) or self.depth > 6:
            return U                                   # (awaited twice: a RuntimeError; too deep: stays pending)
        self.pending = [c for c in self.pending if c is not co]
        return self.call_func(co.func, co.args, co.kw)

    def flush_pending(self, env):
        """Coroutines the code made but did not run through asyncio.run / await (gather, create_task, an event loop):
        what they write is not known."""
        while self.pending:
            self.unknown_writes(self.pending.pop().func.node.body, env)

    def argparse(self, p, m, args, kw):
        """argparse in the crop tracer: add_argument of options (store / store_true /
        store_false / store_const; a default; type int / float / str applied to a string default), set_defaults, and
        parse_args() / parse_known_args() of a program that got no command-line arguments (the python tool), or of an
        empty list: a namespace of the defaults. Anything else (positional or required arguments, nargs, other actions,
        other types, groups ...) leaves the parser unknown."""
        if m == "add_argument":
            act = kw.get("action", "store")
            if not args or not all(isinstance(a, str) and a.startswith("-") for a in args) or "nargs" in kw or \
                    kw.get("required", False) is not False or \
                    act not in ("store", "store_true", "store_false", "store_const", "help", "version"):
                p.ok = False
                return None
            if act in ("help", "version"):
                return None
            dest = kw.get("dest")
            if dest is None:
                long = [a for a in args if a.startswith("--")]
                dest = (long[0] if long else args[0]).lstrip("-").replace("-", "_")
            if not isinstance(dest, str):
                p.ok = False
                return None
            v = kw.get("default", False if act == "store_true" else True if act == "store_false" else None)
            typ = kw.get("type")
            if isinstance(v, str) and typ is not None:
                try:
                    v = typ(v) if typ in (int, float, str) else U
                except ValueError:
                    v = U
            p.values[dest] = U if _opaque(v) else v     # (default=argparse.SUPPRESS: no such attribute)
            return None
        if m == "set_defaults" and not args:
            p.values.update({k: U if _opaque(v) else v for k, v in kw.items()})
            return None
        if m in ("parse_args", "parse_known_args"):
            given = args[0] if args else kw.get("args")
            if not p.ok or len(args) > 1 or not (given is None and self.noargs or given in ([], ())):
                return U
            ns = _Obj(_Cls(None, {}), p.values)
            return (ns, []) if m == "parse_known_args" else ns
        if m not in ("print_help", "print_usage", "format_help", "format_usage"):
            p.ok = False
        return U

    def call_lambda(self, lam, x):
        a = lam.node.args
        if a.vararg or a.kwarg or a.kwonlyargs or len(a.posonlyargs + a.args) != 1:
            return U
        local = dict(self.env)
        local[(a.posonlyargs + a.args)[0].arg] = x
        return self.ev(lam.node.body, local)

    def call_func(self, f, args, kw):
        node = f.node
        a = node.args
        if a.vararg or a.kwarg:
            return U
        local = dict(f.genv if f.genv is not None else self.env)
        params = [p.arg for p in a.posonlyargs + a.args]
        defaults = a.defaults
        if len(args) > len(params):
            return U
        for i, p in enumerate(params):
            if i < len(args):
                local[p] = args[i]
            elif p in kw:
                local[p] = kw[p]
            else:
                j = i - (len(params) - len(defaults))
                local[p] = self.ev(defaults[j], self.env) if 0 <= j < len(defaults) else U
        for p, d in zip(a.kwonlyargs, a.kw_defaults):
            local[p.arg] = kw[p.arg] if p.arg in kw else (self.ev(d, self.env) if d is not None else U)
        if not isinstance(node, _ast.Lambda) and any(isinstance(x, (_ast.Yield, _ast.YieldFrom)) for x in _ast.walk(node)):
            # a generator's body does not run to its end at the call (with cd(d): ...
            # runs the with body between its os.chdir(d) and its finally): what it writes and where it leaves the
            # working directory are not known
            self.unknown_writes(node.body, local)
            if any(isinstance(x, _ast.Attribute) and x.attr == "chdir" for x in _ast.walk(node)):
                self.chdir(U)
            return U
        self.depth += 1
        try:
            if isinstance(node, _ast.Lambda):
                return self.ev(node.body, local)
            self.block(node.body, local)
        except _Ret as r:
            return r.v
        except _Unsure:
            return U
        finally:
            self.depth -= 1
        return None

    def run_code(self, code):
        if len(code) > 400_000:
            self.writes["\0any"] = None
            return
        try:
            tree = _ast.parse(code)
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            return
        # the code runs as a script (python tool, python3 x.py / -c / heredoc)
        self.env.setdefault("__name__", "__main__")
        try:
            self.block(tree.body, self.env)
        except (_Stop, RecursionError, _Unsure):
            self.unknown_writes(tree.body, self.env)
        except (_Ret, _Break, _Continue):
            pass
        self.flush_pending(self.env)


def _clone(v, depth=0):
    if isinstance(v, _Img):
        return v.copy()
    if isinstance(v, _Obj):          # a branch changes its own copy: after an unknown test the instance is unknown
        return _Obj(v.cls, {k: _clone(x, depth + 1) for k, x in v.attrs.items()} if depth < 3 else {})
    if isinstance(v, _Parser):
        c = _Parser()
        c.values, c.ok = dict(v.values), v.ok
        return c
    if depth < 3 and isinstance(v, list):
        return [_clone(x, depth + 1) for x in v]
    if depth < 3 and isinstance(v, dict):
        return {k: _clone(x, depth + 1) for k, x in v.items()}
    return v


def _as_load(t):
    """The expression that reads an assignment target (for x += 1)."""
    if isinstance(t, _ast.Name):
        return _ast.Name(id=t.id, ctx=_ast.Load())
    if isinstance(t, _ast.Subscript):
        return _ast.Subscript(value=t.value, slice=t.slice, ctx=_ast.Load())
    if isinstance(t, _ast.Attribute):
        return _ast.Attribute(value=t.value, attr=t.attr, ctx=_ast.Load())
    return t


# ------------------------------------------------------------------------------------------------ the run tracer
class _Trace:
    """Image provenance over one run's steps (state.history), cached per run in state.cache."""

    def __init__(self, steps, gold_dir):
        self.steps, self.gold = list(steps), (_Path(gold_dir) if gold_dir else None)
        self._writes, self._sizes, self._listing = {}, {}, None
        self._dcm = None

    # -- DICOM materials (see the module docstring): {workspace-relative path: file}; empty for almost every task
    def dicom_files(self):
        if self._dcm is None:
            self._dcm, self._env = {}, []
            if self.gold is not None:
                task = self.gold.parent
                mat = task / "materials"
                cands = [(q.relative_to(mat).as_posix(), q) for q in mat.rglob("*") if q.is_file()] if mat.is_dir() else []
                self._env = _env_copies(task)
                self._dcm = {rel: q for rel, q in cands + self._env if _is_dicom(q)}
        return self._dcm

    @property
    def dicom(self):
        return bool(self.dicom_files())

    def _dicom(self, rel):
        f = self.dicom_files().get(rel)
        if f is None:
            return None
        key = ("dcm", rel)
        if key not in self._sizes:
            info = _dicom_parse(f)
            self._sizes[key] = (info["cols"], info["rows"]) if info else None
        size = self._sizes[key]
        if not size:
            return None
        box = (0, 0, size[0], size[1])
        return _Img([(rel, box, box)], size)

    # -- task materials (only files inside <task>/materials are ever opened, and only for their size)
    def _material(self, rel):
        if self.gold is None or not rel or rel.startswith("/") or rel.startswith("_teb/") or ".." in rel.split("/"):
            return None
        root = (self.gold.parent / "materials").resolve()
        f = (root / rel).resolve()
        if root not in f.parents or not f.is_file() or not _IMG.search(rel):
            return None
        if rel not in self._sizes:
            try:
                from PIL import Image
                with Image.open(f) as im:
                    self._sizes[rel] = tuple(im.size)
            except Exception:  # noqa: BLE001
                self._sizes[rel] = None
        size = self._sizes[rel]
        if not size:
            return None
        box = (0, 0, size[0], size[1])
        return _Img([(rel, box, box)], size)

    # -- what step k wrote, and what an image path holds before step k
    def writes(self, k):
        for j in range(k + 1):                 # in order: later steps only look up earlier, already cached ones
            if j not in self._writes:
                self._writes[j] = {}
                if j < len(self.steps) and _ran(self.steps[j]):
                    try:
                        self._writes[j] = _step_writes(self, j)
                    except Exception:  # noqa: BLE001
                        self._writes[j] = {"\0any": None}
        return self._writes[k]

    def provenance(self, rel, before, dicom=False):
        """What the file holds before step `before` (dicom=True: as a DICOM material read by pydicom)."""
        last = min(before, len(self.steps))
        hit = None
        for k in range(last - 1, -1, -1):
            w = self.writes(k) if _ran(self.steps[k]) else {}
            if rel in w:
                hit = (k, w[rel])
                break
        start = hit[0] + 1 if hit else 0
        base = _pp.basename(rel)
        for k in range(start, last):           # a later step that may have rewritten the file without being modelled
            s = self.steps[k]
            # a step the tool server killed (timeout) ran up to the kill (_ran)
            if not _ran(s) or s.get("tool") not in ("python", "shell"):
                continue
            w = self.writes(k)
            text = str(_args(s).get("code") or _args(s).get("command") or "")
            lv = self.rewrite_level(k, base, rel)
            names = [base]
            # a symlink / hard link to the file made by this or an earlier step - a write
            # through the link is a write of the file (in the step that made the link, the link itself is not)
            for j, alias, kind in self.aliases(rel, k):
                ab = _pp.basename(alias)
                if _wild(alias):                    # a link whose name is not known: any write that can be it counts
                    t = alias.replace(_W, "\2").replace(_D, "0")
                    la = self.rewrite_level(k, _pp.basename(t), t, nolink=j == k)
                    lv = max(lv, 2 if la else 0)
                elif kind == "file":
                    # a link to the file itself. Replacing or removing the link
                    # (ln -sf, mv / os.replace onto it, rm) does not touch the file (nolink="entry"), and a write after an
                    # unconditional rm / mv / ln -f of the link (this step, or an earlier one: link_gone) makes a new file
                    if not self.link_gone(alias, j, k):
                        lv = max(lv, self.rewrite_level(k, ab, alias, nolink="entry"))
                        names.append(ab)
                else:                               # a link to a directory holding the file: alias/<file> is the file
                    lv = max(lv, self.rewrite_level(k, ab, alias, nolink=j == k))
                    names.append(ab)
            named = any(b in text for b in names)
            if lv == 2 or lv == 1 and named:
                return None
            if lv == 1 and _MAY_NAME.search(text) and not _conclusive(s, self.walk(k)):
                return None
            # a write the symbolic run could not name ("\0any") counts only when the syntax analysis did not see
            # all of the step's code (_conclusive)
            if named and "\0any" in w and not _conclusive(s, self.walk(k)):
                return None
        if hit:
            return None if dicom else hit[1]
        return self._dicom(rel) if dicom else self._material(rel)

    def rewrite_level(self, k, base, rel, members=True, nolink=False):
        """_rewrite_level of step k for the file rel (cached per run); archives that are task materials list their members
        (members=False: no member lists; "none": extractions write nothing - used when checking whether an archive itself
        was rewritten before the step that extracts it). nolink: links the step makes are not writes (aliases)."""
        key = (k, base, rel, members, nolink)
        cache = self.__dict__.setdefault("_rw", {})
        if key not in cache:
            mem = (lambda arc, cwd: []) if members == "none" else \
                (lambda arc, cwd: self.archive_members(arc, cwd, k)) if members else None   # noqa: E731
            cache[key] = _rewrite_level(self.steps[k], base, rel, members=mem, resolve=self.resolver(k), walk=self.walk(k),
                                        nolink=nolink)
        return cache[key]

    def resolver(self, k):
        """resolve(absolute path) -> text of a script / module file as the steps before k wrote it.
        resolve.hint(path): what is known of a file whose text is not - the texts the steps before k
        wrote into it and the steps that changed or ran it (for code that runs it: does that code name the material?)."""
        def resolve(path):
            if not isinstance(path, str) or _wild(path):
                return None
            return self.script(_key(path), k, expanded=True)

        def hint(path):
            if not isinstance(path, str) or _wild(path):
                return ""
            return self.script_hint(_key(path), k)

        def known(d):
            """absolute paths of the files in directory d whose text
            a step before k wrote (write / edit tool, a shell text with a known text)."""
            out = set()
            for j in range(min(k, len(self.steps))):
                s = self.steps[j]
                if not _ran(s):
                    continue
                a = _args(s)
                if s.get("tool") in ("write", "edit"):
                    p = _key(a.get("path") or a.get("file_path"))
                    out.add(p if p.startswith("/") else "/workspace/" + p)
                elif s.get("tool") == "shell":
                    out.update(self.walk(j).files)
            return [p for p in out if _pp.dirname(p) == d]
        resolve.hint, resolve.known = hint, known
        return resolve

    def aliases(self, rel, k):
        """[(step, path, kind)] links to the file rel (kind "file") or to a directory holding it ("dir") that steps up to
        k made: ln [-s], link, cp -l / -s, os.symlink / os.link, Path.symlink_to / hardlink_to. A symlink's target is taken relative to the working directory and to the link's directory (either may be
        meant)."""
        target = rel if rel.startswith("/") else "/workspace/" + rel
        out = []
        for j in range(min(k + 1, len(self.steps))):
            for src, dst, cwd in self.links(j):
                c = cwd if isinstance(cwd, str) and cwd.startswith("/") else "/workspace"
                d = _norm(dst if dst.startswith(("/", _W)) else c.rstrip("/") + "/" + dst)
                for t in {_norm(src if src.startswith(("/", _W)) else base.rstrip("/") + "/" + src)
                          for base in (c, _dirname(d) or "/")}:
                    if _wmatch(t, target):
                        out += [(j, d, "file"), (j, d.rstrip("/") + "/" + _pp.basename(target), "file")]   # the link, or one inside d
                    elif not _wild(t) and target.startswith(t.rstrip("/") + "/"):
                        out.append((j, d.rstrip("/") + target[len(t.rstrip("/")):], "dir"))
        return [(j, a if a.startswith("/") and not a.startswith("/workspace/") else _key(a), kd) for j, a, kd in out]

    def link_gone(self, alias, j, k):
        """A step after j and before k removed or replaced the link `alias`: a shell
        command that certainly ran (_entry_op), or a top-level os.remove / os.unlink / os.replace / os.rename /
        Path(..).unlink() of a python step that ran to its end (_py_entry_op)."""
        for m in range(j + 1, min(k, len(self.steps))):
            s = self.steps[m]
            text = str(_args(s).get("command") or _args(s).get("code") or "")
            if not _ran(s) or not _re.search(r"\b(?:rm|unlink|mv|ln|remove|replace|rename)\b", text):
                continue
            if s.get("tool") == "shell":
                w = self.walk(m)
                if w is not None and any(i in w.uncond and _entry_op(ev, alias) for i, ev in enumerate(w.events)):
                    return True
            elif s.get("tool") == "python" and _ok(s) and "Traceback (most recent call last)" not in str(s.get("output") or "") \
                    and _py_entry_op(text, alias, _workdir(s)):
                return True
        return False

    def links(self, j):
        """[(target, link, cwd)] the links step j makes (cached)."""
        cache = self.__dict__.setdefault("_links", {})
        if j not in cache:
            cache[j] = []
            s = self.steps[j]
            if _ran(s) and s.get("tool") == "shell" and _re.search(r"\bln\b|\bcp\b|\blink\b", str(_args(s).get("command") or "")):
                w = self.walk(j)
                for ev in w.events if w is not None else ():
                    if ev[0] == "cmd" and ev[1] and _sh_links(ev[1]):
                        for av in _sh_variants(ev[1]):
                            cache[j] += [(src, dst, c) for c in ev[3] for src, dst in _sh_link_pairs(av)]
            elif _ran(s) and s.get("tool") == "python" and _re.search(r"link", str(_args(s).get("code") or "")):
                try:
                    sc = _PyScan("\0none\0", None, _workdir(s), argv=_PYTOOL_ARGV)
                    sc.run(_ast.parse(str(_args(s).get("code") or "")))
                    cache[j] = list(sc.links)
                except Exception:  # noqa: BLE001
                    cache[j] = []
        return cache[j]

    def walk(self, k):
        """_ShWalk of shell step k (cached), reading the scripts earlier steps wrote; None for other tools."""
        cache = self.__dict__.setdefault("_walks", {})
        if k not in cache:
            s = self.steps[k] if k < len(self.steps) else {}
            cache[k] = None
            if s.get("tool") == "shell":
                cache[k] = _ShWalk(self.resolver(k)).walk(str(_args(s).get("command") or "")[:400_000], _workdir(s))
        return cache[k]

    def archive_members(self, arc, cwd, before):
        """Member names of an archive that is an unchanged task material, else None. an archive any step up to and including the extracting one may have written (zipfile 'w' /
        'a', tar -c / -r, zip, python -m zipfile -c) is not unchanged."""
        if not isinstance(arc, str) or _W in arc or _D in arc or self.gold is None:
            return None
        rel = _key(arc, cwd if isinstance(cwd, str) and _W not in cwd else "/workspace")
        if rel.startswith("/") or ".." in rel.split("/"):
            return None
        if any(rel in self.writes(j) or "\0any" in self.writes(j) for j in range(min(before, len(self.steps)))):
            return None
        if any(_ran(self.steps[j]) and self.steps[j].get("tool") in ("python", "shell")
               and self.rewrite_level(j, _pp.basename(rel), rel, members="none" if j == before else False)
               for j in range(min(before + 1, len(self.steps)))):
            return None
        root = (self.gold.parent / "materials").resolve()
        f = (root / rel).resolve()
        if root not in f.parents or not f.is_file():
            return None
        import tarfile
        import zipfile
        try:
            if zipfile.is_zipfile(f):
                with zipfile.ZipFile(f) as z:
                    return [n for n in z.namelist() if not n.endswith("/")]
            if tarfile.is_tarfile(f):
                with tarfile.open(f) as t:
                    return [m.name for m in t.getmembers() if not m.isdir()]
        except Exception:  # noqa: BLE001
            return None
        return None

    def written(self, rel, before):
        """Some step before `before` wrote the file rel (modelled)."""
        return any(rel in self.writes(j) for j in range(min(before, len(self.steps))) if _ran(self.steps[j]))

    def page_area(self, source):
        return self._sizes.get(("page", source))

    def known_files(self, before, current):
        files = {f for f in current if not f.startswith("\0")}
        for k in range(min(before, len(self.steps))):
            if _ran(self.steps[k]):
                files.update(f for f in self.writes(k) if not f.startswith("\0"))
        if self.gold is not None:
            if self._listing is None:
                mat = self.gold.parent / "materials"
                self._listing = sorted(p.relative_to(mat).as_posix() for p in mat.rglob("*") if p.is_file()) if mat.is_dir() else []
                if self.dicom:
                    self._listing = sorted(set(self._listing) | {rel for rel, _ in self._env})
            files.update(self._listing)
        return files

    def glob(self, pattern, before, current, cwd):
        import fnmatch
        pat = _key(pattern, cwd)
        if self.dicom:
            # exact glob: component by component, directories included (a known file implies its parent directories)
            if "**" in pat:
                return U
            files = self.known_files(before, current)
            cands = set(files)
            for f in files:
                segs = f.split("/")
                cands.update("/".join(segs[:i]) for i in range(1, len(segs)) if "/".join(segs[:i]))
            parts = pat.split("/")
            out = sorted(c for c in cands if len(c.split("/")) == len(parts)
                         and all(fnmatch.fnmatchcase(x, y) for x, y in zip(c.split("/"), parts)))
        else:
            out = sorted(f for f in self.known_files(before, current) if fnmatch.fnmatchcase(f, pat))
        if pattern.startswith("/"):
            return [f if f.startswith("/") else "/workspace/" + f for f in out]
        base = _key(cwd)
        return [f[len(base) + 1:] if base not in ("", ".") and f.startswith(base + "/") else f for f in out]

    def listdir(self, d, before, current, cwd):
        base = _key(d, cwd)
        names = set()
        for f in self.known_files(before, current):
            if base in ("", ".") and "/" not in f:
                names.add(f)
            elif f.startswith(base + "/"):
                names.add(f[len(base) + 1:].split("/")[0])
        return sorted(names)

    def script(self, rel, before, expanded=False):
        """Text of a script file as the latest earlier step wrote it (write tool, or a shell `cat > f <<EOF` heredoc).
        expanded=True: also printf / echo > f, and an unquoted
        heredoc as the shell expanded it. with expanded=True an edit-tool step is applied
        to the text before it (old_string found once, or replace_all; the crop tracer - expanded=False - still does not
        trust edited scripts); a python / shell step that may write the file (a write whose path spells it out) leaves
        it unknown unless its text is known; cached per run."""
        key = (rel, before, expanded)
        cache = self.__dict__.setdefault("_scripts", {})
        if key not in cache:
            try:
                cache[key] = self._script(rel, before, expanded)
            except RecursionError:                   # (not cached: a shallower lookup may still find it)
                return None
        return cache[key]

    def _script(self, rel, before, expanded):
        name = _pp.basename(rel)
        full = rel if rel.startswith("/") else "/workspace/" + rel
        for k in range(min(before, len(self.steps)) - 1, -1, -1):
            s = self.steps[k]
            if not _ran(s):
                continue
            a, tool = _args(s), s.get("tool")
            if tool == "write" and _key(a.get("path") or a.get("file_path")) == rel:
                return str(a.get("content") or "")
            if tool in ("write", "edit") and self.via_link(a, rel, k):
                return None                                  # written through a link to it: not known
            if tool == "edit" and _key(a.get("path") or a.get("file_path")) == rel:
                if not expanded:
                    return None                              # (the crop tracer does not trust edited scripts, as before)
                old, new = str(a.get("old_string") or ""), str(a.get("new_string") or "")
                prev = self.script(rel, k, expanded)
                if prev is None:
                    # an empty old_string creates a file that no earlier step wrote
                    return new if old == "" and not self.script_hint(rel, k) else None
                if a.get("replace_all") in (True, "true", "True") and old and old in prev:
                    return prev.replace(old, new)
                if old and prev.count(old) == 1:
                    return prev.replace(old, new, 1)
                return None                                  # matched loosely (whitespace) or not at all: not known
            cmd = str(a.get("command") or a.get("code") or "")
            # a step whose text does not spell the name may still write the file
            # (sed -i ... *.py, find -name '*.py' -exec sed -i, open('fix' + '.py', 'w'), a glob loop rewriting files):
            # checked by the rewrite analysis (may_write) instead of being skipped (the crop tracer - expanded=False -
            # then gets None, as for edited scripts)
            if name not in cmd and not (tool in ("python", "shell") and self.may_write(k, rel)):
                continue
            if tool == "shell" and expanded:
                w = self.walk(k)
                if w is not None and full in w.files:
                    return None if w.changed(full, w.files_at.get(full, 0)) else w.files[full][0]
            if tool == "python" and expanded:   # open("fix.py", "w").write(src) with a known text
                got = _py_files(cmd, _workdir(s), self.resolver(k)).get(full)
                if got is not None:
                    return got
            if _re.search((r"\btee\b|\bpatch\b" if expanded and tool == "shell" else
                           rf"sed\s+-i|>>\s*\S*{_re.escape(name)}|\btee\b|\bpatch\b") +
                          rf"|open\([^)\n]*{_re.escape(name)}[^)\n]*['\"]a", cmd):
                return None
            if tool == "shell":
                for m in _re.finditer(r"cat\s+>\s*(\S+)\s*<<-?\s*['\"]?(\w+)['\"]?[ \t]*\n(.*?)\n\s*\2\b",
                                      str(a.get("command") or ""), _re.S):
                    if _key(m.group(1), a.get("workdir") or "/workspace") == rel:
                        return m.group(3)
            if tool in ("python", "shell") and self.rewrite_level(k, name, rel, members=False) == 2:
                return None                                  # this step may have written it: the text is not known
        if self.gold is not None and rel and not rel.startswith("/") and ".." not in rel.split("/"):
            root = (self.gold.parent / "materials").resolve()
            f = (root / rel).resolve()
            if root in f.parents and f.is_file() and f.suffix == ".py":
                try:
                    return f.read_text(errors="replace")
                except OSError:
                    return None
        return None

    def script_hint(self, rel, before):
        """What is known of a file whose text is not: "" if no step before `before`
        wrote it; else every text those steps wrote into it (write content, edit strings; also through a link) and the
        text of every python / shell step before `before` that names it or may write it (may_write: the commands that
        changed or ran it)."""
        name = _pp.basename(rel)
        parts, wrote = [], False
        for k in range(min(before, len(self.steps))):
            s = self.steps[k]
            if not _ran(s):
                continue
            a, tool = _args(s), s.get("tool")
            if tool in ("write", "edit") and (_key(a.get("path") or a.get("file_path")) == rel or self.via_link(a, rel, k)):
                wrote = True
                parts += [str(a.get(x) or "") for x in ("content", "old_string", "new_string")]
            elif tool in ("python", "shell"):
                cmd = str(a.get("code") or a.get("command") or "")
                if name in cmd:
                    parts.append(cmd)
                    wrote = wrote or self.rewrite_level(k, name, rel, members=False) == 2
                elif self.may_write(k, rel):
                    parts.append(cmd)
                    wrote = True
        return "\n".join(p for p in parts if p) if wrote else ""

    def may_write(self, k, rel):
        """Python / shell step k may write the file rel although its text does not spell the name: the rewrite analysis gives 2 (a glob / listing / computed name that can be it). Tradeoff (cost:
        every import of numpy / PIL looks for numpy.py / PIL.py through all earlier steps): only steps whose text has
        the name's extension, its stem inside a string ('fix' + '.py'), a listing, or (shell) a glob, find, ls, xargs,
        read or a command substitution are analysed; a name read from a file in Python code without these is not."""
        s = self.steps[k] if k < len(self.steps) else {}
        if not _ran(s) or s.get("tool") not in ("python", "shell"):
            return False
        text = str(_args(s).get("code") or _args(s).get("command") or "")
        stem, ext = _pp.splitext(_pp.basename(rel))
        if not (ext and ext in text or len(stem) > 1 and _re.search(r"['\"][^'\"\n]*" + _re.escape(stem), text) or
                _MAY_NAME.search(text) or
                s.get("tool") == "shell" and _re.search(r"[*?`]|\$\(|\b(?:find|ls|xargs|read|mapfile|readarray)\b", text)):
            return False
        return self.rewrite_level(k, _pp.basename(rel), rel, members=False) == 2

    def via_link(self, a, rel, k):
        """A write / edit tool call (args a) at step k targets rel through a link an earlier step made."""
        p = _key(a.get("path") or a.get("file_path"))
        if not p or p == rel or not any(self.links(j) for j in range(min(k, len(self.steps)))):
            return False
        return any(al == p for _, al, _ in self.aliases(rel, k - 1) if not _wild(al))


_MAY_NAME = _re.compile(r"listdir|iterdir|scandir|\bwalk\(|glob\(|[*?]\.\w{2,4}\b"   # a step may name the file without its literal name
                        # archives and tree copies may hold the file without naming it
                        r"|\b(?:tar|bsdtar|unzip|7z|7za|rsync)\b|extractall|unpack_archive|copytree|zipfile\s+-e|\bcp\s+-\w*[rRa]")

_PY_WRITE = (r"(?:\.save|savefig|imwrite|imsave|shutil\.(?:copy\w*|move)|os\.(?:rename|replace))\s*\([^)\n]*{b}|open\([^)\n]*{b}[^)\n]*['\"][wa]"
             # Path("map.png").write_bytes(...) / .write_text(...) replace the file too
             r"|{b}['\"]\s*\)\s*\.write_(?:bytes|text)\s*\(")


_WRITE_METHODS = {"write_bytes", "write_text", "touch", "symlink_to", "hardlink_to", "unlink"}
_SAVE_CALLS = {"save", "savefig", "imwrite", "imsave", "urlretrieve", "tofile", "to_file", "write_png", "imwritemulti",
               "savetxt", "savez", "savez_compressed", "write_to_file", "mimsave", "mimwrite", "write_image", "save_image"}
_SHELL_CALLS = {"system", "popen", "run", "call", "check_call", "check_output", "Popen", "getoutput", "getstatusoutput"}


def _name_in(v, base):
    """The file name `base` occurs in v as a whole name ("map.png", "dir/map.png"; not "map.png.json", "old_map.png")."""
    return isinstance(v, str) and _re.search(r"(?<![\w.\-])" + _re.escape(base) + _NAME_END, v) is not None


_NAME_END = r"(?![\w\-]|\.\w)"

# a path is reduced to a shape - its literal text with wildcards for the parts that are not known:
# _W ("\0") any text (a variable we could not resolve, a listing element, os.getcwd()), _D ("\1") a number (a loop index,
# an f-string {i:03d}). A shape is compared with the material's full path; relative shapes start at the working directory
# of the step (args.workdir, shell `cd`, os.chdir).
_W, _D = "\0", "\1"


def _wild(s):
    """The shape has a part that is not known."""
    return isinstance(s, str) and (_W in s or _D in s)


def _norm(s):
    """posixpath.normpath that keeps wildcards. a '..' after a part with _W (any text,
    possibly several directories or none) leaves an unknown part below the directory before it (find backup -execdir
    cp {} ../map.png: "backup/<any>/.." is /workspace or below); after a number part (_D) a '..' stays."""
    absolute = s.startswith("/")
    out = []
    for seg in s.split("/"):
        if seg in ("", "."):
            continue
        if seg == ".." and out and out[-1] != ".." and _W in out[-1] and _D not in out[-1]:
            last = out.pop()
            if last == _W and out and out[-1] != ".." and not _wild(out[-1]):
                out.pop()                              # "<any>" may be empty: '..' then leaves the directory before it
            if not out or out[-1] != _W:
                out.append(_W)
            continue
        if seg == ".." and out and out[-1] != ".." and _W not in out[-1] and _D not in out[-1]:
            out.pop()
            continue
        if seg == ".." and absolute and not out:
            continue
        out.append(seg)
    r = "/".join(out)
    return "/" + r if absolute else (r or ".")


_WILD_CACHE = {}


def _wmatch(shape, target):
    """Can the shape be the target text? _W: any text ("\\0/": also nothing), _D: number characters. a scan over the sets of target positions (linear in the shape; the regex this replaces
    backtracked exponentially on paths with many unknown parts)."""
    key = (shape, target)
    r = _WILD_CACHE.get(key)
    if r is not None:
        return r
    n, cur, i, m = len(target), {0}, 0, len(shape)
    while i < m and cur:
        c = shape[i]
        if c == _W:
            lo, r = min(cur), 1
            while i + r < m and shape[i + r] == _W:
                r += 1
            if r == 1 and shape[i + 1:i + 2] == "/":   # an unknown directory part may also be empty
                cur = cur | {j + 1 for j in range(lo, n) if target[j] == "/"}
                i += 2
                continue
            cur = set(range(lo, n + 1))               # any text (an unknown part before "<unknown>/" absorbs it)
            i += r + (1 if shape[i + r:i + r + 1] == "/" else 0)
            continue
        elif c == _D:
            nxt = set()
            for j in cur:
                nxt.add(j)
                while j < n and target[j] in "-+0123456789.eE":
                    j += 1
                    nxt.add(j)
            cur = nxt
        else:
            cur = {j + 1 for j in cur if j < n and target[j] == c}
        i += 1
    r = n in cur
    if len(_WILD_CACHE) > 100000:
        _WILD_CACHE.clear()
    _WILD_CACHE[key] = r
    return r


def _glob_shape(p):
    """A glob pattern as a shape (* ? [..] -> any text)."""
    return _re.sub(r"\*+|\?|\[[^\]]*\]", _W, p)


def _path_level(shape, base, rel=None, cwd="/workspace"):
    """Can the path shape be the material? 2: yes, its file name is written out; 1: only through a part
    that is not known (a variable we could not resolve, a listing, an argument); 0: no. rel: the material's path under
    /workspace (None: only its file name is known, any directory counts); cwd: where relative paths start."""
    if not isinstance(shape, str):
        return 0
    s = shape.strip()
    if len(s) > 1 and s[0] == s[-1] and s[0] in "'\"":
        s = s[1:-1]
    s = s.strip("'\"")
    if not s:
        return 0
    s = _re.sub(r"^/tmp/teb-harness-cwd(?=/|$)", "/workspace", s)
    if rel is None:
        last = s.rstrip("/").rsplit("/", 1)[-1]
        if not _wmatch(last, base):
            return 0
    else:
        target = rel if rel.startswith("/") else "/workspace/" + rel
        if not (s.startswith("/") or s.startswith(_W)):
            c = str(cwd or "/workspace")
            if not (c.startswith("/") or c.startswith(_W)):
                c = "/workspace/" + c
            s = c.rstrip("/") + "/" + s
        s = _norm(s)
        if not _wmatch(s, target):
            return 0
        last = s.rsplit("/", 1)[-1]
    return 1 if (_W in last or _D in last) else 2


def _same_path(p, base, rel=None, cwd="/workspace"):
    """A literal path p can name the material (rel: its path under /workspace; another directory is another file)."""
    return _path_level(p, base, rel, cwd) > 0


def _lists(pattern, base, rel=None, cwd="/workspace"):
    """A glob / listing pattern ("*.png", "crops/*.png", "/workspace/*.png") can list the material."""
    return _path_level(_glob_shape(pattern.strip().strip("'\"").rstrip("/")), base, rel, cwd) > 0


def _join(parts):
    """os.path.join of shapes (an absolute part starts over)."""
    out = ""
    for p in parts:
        if p.startswith("/") or not out:
            out = p
        else:
            out = out.rstrip("/") + "/" + p
    return out


def _basename(s):
    return s.rstrip("/").rsplit("/", 1)[-1] if s.rstrip("/") else s


def _dirname(s):
    t = s.rstrip("/")
    return t.rsplit("/", 1)[0] if "/" in t else ""


def _splitext(s):
    """(root, extension) of a shape; an extension that is not known is a wildcard."""
    b = _basename(s)
    i = b.rfind(".")
    if i <= 0:
        return s, (_W if _W in b else "")
    if _W in b[i:] or _D in b[i:]:
        return s[:len(s) - len(b) + i] + _W, _W
    return s[:len(s) - len(b) + i], b[i:]


_NP = ("N",)          # a value that is not known to be a path (an object, an image, an unmodelled call's result ...)
# True / False / None are known (dead alternatives: `dst or src` with dst given, `x if
# FLAG else y` with FLAG = False, a parameter defaulting to False / None, argparse parse_args(None))
_TRUE, _FALSE, _NONE = ("B", True), ("B", False), ("None",)


class _Alt(str):
    """A path shape standing for several alternatives (merged branches, collection elements): its truth value is not
    known, and it is not exactly the material (shutil.copy(src, dst) with src one of several names)."""

    def __repr__(self):
        return "Alt(" + str.__repr__(self) + ")"

_NUM = ("#",)         # a number
_IMP = ("X",)         # a value that cannot exist when the code ran (sys.argv[1] of a script run without arguments)
_CWD = "\0cwd"        # environment key of the working directory
_PYTOOL_ARGV = ("/tmp/teb_" + _W + ".py",)   # sys.argv of the python tool (exec_server runs python3 /tmp/teb_XXXX.py)
# _W / _D inside Python text the shell expanded (NUL cannot be parsed). identifier
# letters (U+1401 / U+1402), so that an unknown value in a code position - crop(($X, $Y, ...)) with X from $(( )), read
# or a loop - still parses (an unknown name); in a string it is the wildcard again (ev)
_CODE_W, _CODE_D = "\u1401", "\u1402"


def _code(text):
    return text.replace(_W, _CODE_W).replace(_D, _CODE_D) if _W in text or _D in text else text
_PY_BUILTINS = set(dir(__import__("builtins")))
_SCAN_CACHE = {}


class _Found(Exception):
    pass


def _deco_name(d):
    """Last name of a decorator / base class expression (functools.lru_cache(maxsize=1) -> "lru_cache")."""
    d = d.func if isinstance(d, _ast.Call) else d
    return d.attr if isinstance(d, _ast.Attribute) else d.id if isinstance(d, _ast.Name) else ""


# decorators that call the function with the arguments it was given
_PLAIN_DECOS = {"staticmethod", "classmethod", "property", "setter", "getter", "deleter", "abstractmethod",
                "cached_property", "lru_cache", "cache", "wraps", "contextmanager", "asynccontextmanager", "dataclass",
                "total_ordering", "singledispatch", "overload", "override", "final", "jit", "njit", "no_grad",
                "inference_mode", "fixture"}
_MUTATORS = {"exec", "eval", "globals", "setattr", "delattr"}
_MUTATOR_ATTRS = {"__dict__", "__defaults__", "__kwdefaults__", "__globals__", "__code__", "__setattr__", "f_locals",
                  "f_globals", "f_back", "__builtins__"}


def _mutates(tree):
    """The code may change a variable / attribute in a way _PyScan does not follow:
    exec / eval, globals() / locals() / vars(), setattr / delattr, fn.__defaults__, obj.__dict__, frames. Then no branch
    test is taken as known (a value the scan holds may be stale: exec('inplace = True') after inplace = False). Tradeoff:
    the whole code loses the branch selection, not only the values such a call may touch."""
    for x in _ast.walk(tree):
        if isinstance(x, _ast.Call) and isinstance(x.func, _ast.Name) and x.func.id in _MUTATORS:
            return True
        if isinstance(x, _ast.Attribute) and x.attr in _MUTATOR_ATTRS:
            return True
        # locals() / vars(): only when the dict is written (vars(a)["x"] = 1, .update) or kept (d = vars(a)); print(vars(args))
        # and other reads do not count
        held = x.value if isinstance(x, (_ast.Subscript, _ast.Attribute, _ast.Assign, _ast.AnnAssign, _ast.NamedExpr)) \
            and not (isinstance(x, _ast.Subscript) and isinstance(x.ctx, _ast.Load)) else None
        if isinstance(held, _ast.Call) and isinstance(held.func, _ast.Name) and held.func.id in ("locals", "vars"):
            return True
    return False


class _PyScan:
    """Abstract walk of Python code for writes that may hit one file (see _py_rewrites)."""
    MAX_DEPTH = 5
    BUDGET = 80000

    def __init__(self, base, rel, cwd, members=None, argv=None, environ=None, resolve=None):
        self.base, self.rel, self.members = base, rel, members
        self.level = 0
        self.budget, self.stack, self.memo, self.returns = self.BUDGET, [], {}, []
        self.funcs, self.called, self.star = [], set(), False
        self.objs = {}                               # instances of classes defined in the code: id -> (class, attributes)
        self.clsattrs = {}                           # class-level assignments of those classes
        self.freecache = {}
        self.env0 = {_CWD: cwd or "/workspace", "__name__": "__main__"}
        # sys.argv as the command gave it (None: not known), the environment variables
        # the shell command set (others are unset in the exec server: os.environ.get(K, default) is the default), files
        # the code writes with a known text (json.dump then json.load, a script then subprocess), argparse parsers
        self.argv = argv
        self.environ = dict(environ or ())
        self.resolve = resolve
        self.files, self.parsers, self.lists, self.yields, self.modules = {}, {}, False, [], {}
        self.defaults, self.sys_path, self.links, self.nolink = {}, [], [], False
        self.noprune = False         # values may change in ways the scan does not follow: no test is known (_mutates)
        if argv:
            self.env0["__file__"] = argv[0] if isinstance(argv[0], str) else _W

    # -- path values
    def s(self, v):
        """v used as a string."""
        if isinstance(v, tuple) and v[0] == "RD":
            self.lists = True
        return v if isinstance(v, str) else _D if v is _NUM else "\4" if v is _IMP else _W

    def lvl(self, v, env):
        return _path_level(v, self.base, self.rel, env.get(_CWD)) if isinstance(v, str) else 0

    def note(self, v, env):
        """A write to the path value v."""
        if isinstance(v, tuple) and v[0] == "RD":
            self.lists, v = True, _W                 # a name read from a file
        if v is _NP or isinstance(v, tuple) and v[0] == "M" and not v[1].startswith(("sys.std", "io.", "_io.")):
            # a destination the analysis does not know (an unmodelled call's result,
            # a value read from a file, a module attribute) may be the file: an unknown path, not silently another file
            v = _W
        if not isinstance(v, str):
            return
        lv = self.lvl(v, env)
        if lv > self.level:
            self.level = lv
            if lv == 2:
                raise _Found

    def rank(self, v, env, depth=0):
        if isinstance(v, str):
            return self.lvl(v, env)
        if v in (_TRUE, _FALSE, _NONE):
            return -1                                # any other alternative stands for the mix
        if depth > 3 or not isinstance(v, tuple):
            return 0
        if v[0] in ("L", "TD"):
            return self.rank(v[1], env, depth + 1)
        if v[0] == "T":
            return max((self.rank(x, env, depth + 1) for x in v[1]), default=0)
        if v[0] == "D":
            return max((self.rank(x, env, depth + 1) for x in v[1].values()), default=0)
        return 0

    def pick(self, vs, env):
        """One value standing for alternatives: the one that can name the file (most directly) wins (a value that cannot
        exist, e.g. sys.argv[1] of the python tool, is left out)."""
        best, bl = None, -2
        vs = [v for v in vs if v is not _IMP] or list(vs)
        for v in vs:
            r = self.rank(v, env)
            if r > bl:
                best, bl = v, r
        if best is None:
            return _W
        if any(v != best or type(v) is not type(best) for v in vs):
            # several different alternatives - the shape keeps what the best one says
            # about the path, but neither its truth nor that it is exactly one name is known
            if isinstance(best, tuple) and best[0] == "T" and all(isinstance(v, tuple) and v[0] == "T" and
                                                              len(v[1]) == len(best[1]) for v in vs):
                # pairs from different branches: element by element (src, dst = one pair or the other)
                return ("T", [self.pick([v[1][i] for v in vs], env) for i in range(len(best[1]))])
            if all(isinstance(v, tuple) and v[0] == "D" for v in vs):
                keys = list(dict.fromkeys(k for v in vs for k in v[1]))
                return ("D", {k: self.pick([v[1][k] for v in vs if k in v[1]], env) for k in keys})
            return best if isinstance(best, _Alt) else _Alt(best) if isinstance(best, str) else \
                _NP if best in (_TRUE, _FALSE, _NONE) else best
        return best

    def test(self, v):
        """The truth of a value that selects a branch: not known in code that may change
        values without the scan seeing it (self.noprune, _mutates) - a known-looking value may be stale there."""
        return None if self.noprune else self.truth(v)

    @staticmethod
    def truth(v):
        """True / False when the value's truth is known (a plain string, True / False / None), else None."""
        if v in (_TRUE, _FALSE):
            return v[1]
        if v == _NONE:
            return False
        if isinstance(v, str) and not isinstance(v, _Alt):
            if v.replace(_W, "").replace(_D, ""):
                return True                          # a path shape with known characters is not empty
            return False if v == "" else None
        return None

    def elem(self, v, env):
        """An element of the collection v."""
        if isinstance(v, tuple):
            k = v[0]
            if k == "L":
                return v[1]
            if k == "T":
                return self.pick(v[1], env) if v[1] else _W
            if k == "D":
                return self.pick([x for x in v[1] if isinstance(x, str)], env) if any(isinstance(x, str) for x in v[1]) else _W
            if k == "RD":
                return v
            if k == "H" or k == "M" and v[1] in ("sys.stdin", "fileinput.input"):
                self.lists = True                    # lines of a file: names in it are a listing
                return _W
            return _NP
        return _W if isinstance(v, str) else _NP

    def merge(self, a, b):
        out = dict(a)
        for k, v in b.items():
            if k not in out:
                out[k] = v
            elif out[k] is not v and out[k] != v:
                out[k] = _W if k == _CWD else self.pick([out[k], v], out)
        return out

    # -- expressions
    def ev(self, n, env):
        self.budget -= 1
        if self.budget < 0:
            raise _Stop
        T = _ast
        if isinstance(n, T.Constant):
            v = n.value
            if isinstance(v, str):
                return v.replace(_CODE_W, _W).replace(_CODE_D, _D) if _CODE_W in v or _CODE_D in v else v
            if v is True or v is False:
                return _TRUE if v else _FALSE
            if v is None:
                return _NONE
            return _NUM if isinstance(v, (int, float)) and not isinstance(v, bool) else _NP
        if isinstance(n, T.Name):
            if n.id in env:
                return env[n.id]
            return ("M", n.id) if n.id in _PY_BUILTINS else (_NP if self.star else _W)
        if isinstance(n, T.JoinedStr):
            out, alt = [], False
            for x in n.values:
                if isinstance(x, T.Constant):
                    out.append(str(x.value).replace(_CODE_W, _W).replace(_CODE_D, _D))
                elif isinstance(x, T.FormattedValue):
                    v = self.ev(x.value, env)
                    spec = "".join(str(c.value) for c in x.format_spec.values if isinstance(c, T.Constant)) \
                        if isinstance(x.format_spec, T.JoinedStr) else ""
                    numeric = _re.fullmatch(r".*[dfFeEgGxXobn%]|0\d+", spec) is not None
                    out.append(_D if numeric or v is _NUM else self.s(v))
                    alt = alt or isinstance(v, _Alt)
            return _Alt("".join(out)) if alt else "".join(out)
        if isinstance(n, T.BinOp):
            left, right = self.ev(n.left, env), self.ev(n.right, env)
            return self.alt(self.binop(n.op, left, right), left, right)
        if isinstance(n, T.Call):
            return self.call(n, env)
        if isinstance(n, T.Attribute):
            recv = self.ev(n.value, env)
            return self.alt(self.attr(recv, n.attr), recv)
        if isinstance(n, T.Subscript):
            recv = self.ev(n.value, env)
            return self.alt(self.sub(recv, n.slice, env), recv)
        if isinstance(n, (T.List, T.Tuple, T.Set)):
            vals = []
            for e in n.elts:
                if isinstance(e, T.Starred):
                    v = self.ev(e.value, env)
                    vals.extend(v[1] if isinstance(v, tuple) and v[0] == "T" else [self.elem(v, env)])
                else:
                    vals.append(self.ev(e, env))
            return ("T", vals)
        if isinstance(n, T.Dict):
            d = {}
            for k, v in zip(n.keys, n.values):
                vv = self.ev(v, env)
                if k is None:
                    if isinstance(vv, tuple) and vv[0] == "D":
                        d.update(vv[1])
                    continue
                kv = self.ev(k, env)
                key = kv if isinstance(kv, str) and _W not in kv and _D not in kv else None
                d[key] = vv if key is not None or None not in d else self.pick([d[None], vv], env)
            return ("D", d)
        if isinstance(n, (T.ListComp, T.SetComp, T.GeneratorExp, T.DictComp)):
            local = dict(env)
            for g in n.generators:
                self.bind(g.target, self.elem(self.ev(g.iter, local), local), local)
                for c in g.ifs:
                    self.ev(c, local)
            if isinstance(n, T.DictComp):
                self.ev(n.key, local)
                return ("D", {None: self.ev(n.value, local)})
            return ("L", self.ev(n.elt, local))
        if isinstance(n, T.IfExp):
            t = self.test(self.ev(n.test, env))
            if t is not None:
                return self.ev(n.body if t else n.orelse, env)
            return self.pick([self.ev(n.body, env), self.ev(n.orelse, env)], env)
        if isinstance(n, T.BoolOp):
            # `a or b` is a when a is true, b when a is false (b is not evaluated); unknown: either
            alts, stop = [], isinstance(n.op, T.Or)
            for i, x in enumerate(n.values):
                v = self.ev(x, env)
                t = self.test(v)
                if i == len(n.values) - 1 or t is stop:
                    alts.append(v)
                    break
                if t is None:
                    alts.append(v)
            return self.pick(alts, env)
        if isinstance(n, T.NamedExpr):
            v = self.ev(n.value, env)
            self.bind(n.target, v, env)
            return v
        if isinstance(n, T.Compare):
            vals = [self.ev(n.left, env)] + [self.ev(c, env) for c in n.comparators]
            return self.compare(n.ops, vals)
        if isinstance(n, T.UnaryOp):
            v = self.ev(n.operand, env)
            if isinstance(n.op, T.Not) and self.truth(v) is not None:
                return _FALSE if self.truth(v) else _TRUE
            return _NUM if v is _NUM else _NP
        if isinstance(n, T.Lambda):
            f = ("F", n)
            self.funcs.append((n, env))
            return f
        if isinstance(n, (T.Yield, T.YieldFrom)):        # a generator's items are what its body yields
            v = self.ev(n.value, env) if n.value is not None else _NP
            if self.returns:
                self.returns[-1].append(self.elem(v, env) if isinstance(n, T.YieldFrom) else v)
                self.yields.append(env.get(_CWD))        # where a @contextmanager's `with` body runs
            return _W
        if isinstance(n, (T.Await, T.Starred)):
            return self.ev(n.value, env)
        for c in T.iter_child_nodes(n):
            if isinstance(c, T.expr):
                self.ev(c, env)
        return _W

    @staticmethod
    def alt(r, *vals):
        """A string made from an _Alt is an _Alt (its truth is not known either)."""
        return _Alt(r) if isinstance(r, str) and not isinstance(r, _Alt) and any(isinstance(v, _Alt) for v in vals) else r

    def compare(self, ops, vals):
        """x is None / x is not None / == / != of known values (plain strings, True / False / None): True / False;
        anything else is not known."""
        T = _ast
        en = lambda v: isinstance(v, tuple) and len(v) == 4 and v[0] == "EN"  # noqa: E731
        known = lambda v: v in (_TRUE, _FALSE, _NONE) or isinstance(v, str) and not isinstance(v, _Alt) and not _wild(v) \
            or en(v)  # noqa: E731
        eq = lambda a, b: (a[1:3] == b[1:3]) if en(a) and en(b) else None if en(a) or en(b) else \
            (a == b and type(a) is type(b))  # noqa: E731
        for op, a, b in zip(ops, vals, vals[1:]):
            if isinstance(op, (T.In, T.NotIn)) and known(a):
                if isinstance(b, tuple) and b[0] == "T" and all(known(x) for x in b[1]):
                    hits = [eq(a, x) for x in b[1]]
                    if None in hits:
                        return _NP
                    inside = any(hits)
                elif isinstance(b, str) and isinstance(a, str) and known(b):
                    inside = a in b
                else:
                    return _NP
                if inside != isinstance(op, T.In):
                    return _FALSE
                continue
            if not (known(a) and known(b)):
                return _NP
            if isinstance(op, (T.Is, T.IsNot)) and not (a in (_TRUE, _FALSE, _NONE) or b in (_TRUE, _FALSE, _NONE) or
                                                        en(a) and en(b)):
                return _NP                               # identity of two strings is not defined
            if not isinstance(op, (T.Eq, T.NotEq, T.Is, T.IsNot)):
                return _NP
            same = eq(a, b)
            if same is None:
                return _NP
            if same != isinstance(op, (T.Eq, T.Is)):
                return _FALSE
        return _TRUE

    def binop(self, op, l, r):
        T = _ast
        if isinstance(op, T.Add):
            if isinstance(l, str) or isinstance(r, str):
                return self.s(l) + self.s(r)
            if l is _NUM and r is _NUM:
                return _NUM
            if isinstance(l, tuple) and isinstance(r, tuple) and l[0] == r[0] == "T":
                return ("T", l[1] + r[1])
            if isinstance(l, tuple) and l[0] in ("L", "T") or isinstance(r, tuple) and r[0] in ("L", "T"):
                return ("L", self.pick([self.elem(l, {}), self.elem(r, {})], self.env0))
            return _NP
        if isinstance(op, T.Div):
            if isinstance(l, str) or isinstance(r, str):
                rs = self.s(r)
                return rs if rs.startswith("/") else self.s(l).rstrip("/") + "/" + rs
            return _NUM if l is _NUM and r is _NUM else _NP
        if isinstance(op, T.Mod) and isinstance(l, str):
            args = list(r[1]) if isinstance(r, tuple) and r[0] == "T" else [r]
            def fill(m):
                if m.group(0) == "%%":
                    return "%"
                v = args.pop(0) if args else _W
                return _D if m.group(1) in "dieEfFgGxXo" or v is _NUM else self.s(v)
            return _re.sub(r"%%|%(?:\([^)]*\))?[-+ #0]*\d*(?:\.\d+)?([diouxXeEfFgGcrsa])", fill, l)
        if isinstance(op, T.Mult) and isinstance(l, str) and r is _NUM:
            return _W
        return _NUM if l is _NUM and r is _NUM else _NP

    def attr(self, recv, name):
        if isinstance(recv, tuple):
            k = recv[0]
            if k == "M":
                q = recv[1] + "." + name
                if q == "sys.argv":
                    return ("T", list(self.argv)) if self.argv is not None else ("L", _W)
                if q == "sys.executable":
                    return "/usr/local/bin/python3"
                if q in ("os.sep", "os.path.sep"):
                    return "/"
                if q == "os.curdir":
                    return "."
                if q == "os.devnull":
                    return "/dev/null"
                return ("M", q)
            if k == "I" and name == "filename":
                return recv[1] if isinstance(recv[1], str) else _W
            if k in ("H", "TD") and name == "name":
                return recv[1] if isinstance(recv[1], str) else _W
            if k == "O":
                o = self.objs[recv[1]]
                return o[1][name] if name in o[1] else self.clsattrs.get(id(o[0]), {}).get(name, _W)
            if k == "C":
                return self.clsattrs.get(id(recv[1]), {}).get(name, _W)
            if k == "NS":                                # argparse namespace
                return recv[1].get(name, _W)
            if k == "EN":                                # an Enum member
                return recv[3] if name in ("value", "_value_") else _W if name in ("name", "_name_") else _NP
            if k == "NSM":                               # a module the run wrote
                return recv[1].get(name, _W)
            return _NP
        if isinstance(recv, str):
            # parts of a path that is not fully known keep what is known
            # (Path(f).stem + "_c.png" of a listing element f is "<unknown>_c.png", another file)
            if name == "name":
                return _basename(recv)
            if name == "stem":
                return _splitext(_basename(recv))[0]
            if name == "suffix":
                return _splitext(recv)[1]
            if name == "parent":
                return _W if recv == _W else _dirname(recv) or "."
            if name == "path":
                return recv
            if name == "parts":
                return ("L", _W)
            return _NP
        return _NP

    @staticmethod
    def const_int(n):
        if isinstance(n, _ast.Constant) and isinstance(n.value, int) and not isinstance(n.value, bool):
            return n.value
        if isinstance(n, _ast.UnaryOp) and isinstance(n.op, _ast.USub) and isinstance(n.operand, _ast.Constant) \
                and isinstance(n.operand.value, int):
            return -n.operand.value
        return None

    def sub(self, recv, sl, env):
        T = _ast
        if isinstance(sl, T.Slice):
            for x in (sl.lower, sl.upper, sl.step):
                if x is not None:
                    self.ev(x, env)
            if isinstance(recv, str):
                lo, hi = (self.const_int(sl.lower) if sl.lower is not None else 0), \
                    (self.const_int(sl.upper) if sl.upper is not None else len(recv))
                if _W in recv or _D in recv or lo is None or hi is None or sl.step is not None:
                    return _W
                return recv[lo:hi]
            if isinstance(recv, tuple) and recv[0] == "T" and sl.step is None:
                lo = self.const_int(sl.lower) if sl.lower is not None else 0
                hi = self.const_int(sl.upper) if sl.upper is not None else len(recv[1])
                if lo is not None and hi is not None:
                    return ("T", recv[1][lo:hi])         # sys.argv[1:]
            if isinstance(recv, tuple) and recv[0] in ("L", "T"):
                return recv if recv[0] == "L" else ("L", self.elem(recv, env))
            return _NP
        key = self.ev(sl, env)
        if isinstance(recv, tuple):
            k = recv[0]
            if k == "D":
                d = recv[1]
                if isinstance(key, str) and key in d:
                    return d[key]
                if None in d:
                    return d[None]
                return _W if not isinstance(key, str) or _W in key else _W
            if k == "T":
                i = self.const_int(sl)
                if i is not None and -len(recv[1]) <= i < len(recv[1]):
                    return recv[1][i]
                if i is not None and not any(isinstance(v, str) and _W in v or isinstance(v, tuple) and v[0] == "L"
                                             for v in recv[1]):
                    return _IMP                          # IndexError: this value never existed
                return self.elem(recv, env)
            if k == "L":
                return recv[1]
            if k == "M":
                if recv[1] == "os.environ" and isinstance(key, str) and key in self.environ:
                    return self.pick([v if v is not None else _W for v in self.environ[key]], env)
                return _W                            # os.environ["X"]: set by someone, value not known
            if k == "NS":
                return _NP
            if k == "RD":
                return recv
            return _NP
        if isinstance(recv, str):
            return _W
        return _NP

    def bind(self, t, v, env):
        T = _ast
        if isinstance(t, T.Name):
            env[t.id] = v
        elif isinstance(t, (T.Tuple, T.List)):
            star = any(isinstance(e, T.Starred) for e in t.elts)
            if isinstance(v, tuple) and v[0] == "T" and len(v[1]) == len(t.elts) and not star:
                for e, x in zip(t.elts, v[1]):
                    self.bind(e, x, env)
            else:
                el = self.elem(v, env) if not isinstance(v, str) else _W
                for e in t.elts:
                    self.bind(e, el, env)
        elif isinstance(t, T.Starred):
            self.bind(t.value, ("L", self.elem(v, env) if not (isinstance(v, tuple) and v[0] == "L") else v[1]), env)
        elif isinstance(t, T.Subscript):
            kv = self.ev(t.slice, env)
            base = t.value
            if isinstance(base, T.Name) and isinstance(env.get(base.id), tuple):
                cur = env[base.id]
                # a key known through a variable is that key; an unknown key may be any
                # of them (cfg[k] = True for k in cfg): every value may now be v
                key = kv if isinstance(kv, str) and not isinstance(kv, _Alt) and not _wild(kv) else None
                if cur[0] == "D":
                    d = dict(cur[1])
                    if key is None:
                        for x in [x for x in d if x is not None]:
                            d[x] = self.pick([d[x], v], env)
                    d[key] = v if key is not None or None not in d else self.pick([d[None], v], env)
                    env[base.id] = ("D", d)
                elif cur[0] in ("L", "T"):
                    env[base.id] = ("L", self.pick([self.elem(cur, env), v], env))
            else:
                self.ev(base, env)
        elif isinstance(t, T.Attribute):
            o = self.ev(t.value, env)
            self.set_attr(o, t.attr, v, env)

    def set_attr(self, o, name, v, env):
        """obj.name = v (also setattr). Instances, and classes - Config.OVERWRITE = True -
        and argparse namespaces: these are shared by every branch, so a second value joins the first (either may hold)."""
        if isinstance(o, tuple) and o[0] in ("O", "C", "NS"):     # self.out = ...: the instance's attribute
            attrs = self.objs[o[1]][1] if o[0] == "O" else self.clsattrs.setdefault(id(o[1]), {}) if o[0] == "C" else o[1]
            if name is None:                             # setattr(o, <unknown name>, v): any attribute may now be v
                for x in list(attrs):
                    attrs[x] = self.pick([attrs[x], v], env)
                return
            attrs[name] = v if name not in attrs or attrs[name] == v else self.pick([attrs[name], v], env)

    # -- calls
    def mode_writes(self, mode, default):
        if mode is None:
            mode = default
        if isinstance(mode, str):
            if _W in mode or _D in mode:
                return True
            return _re.fullmatch(r"[rwxabtU+]{1,5}", mode) is not None and any(c in mode for c in "wax+")
        return True

    @staticmethod
    def os_open_writes(node):
        """os.open flags: True unless they are plain read-only flags."""
        if node is None:
            return False
        if isinstance(node, _ast.Constant) and isinstance(node.value, int):
            import os
            return bool(node.value & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
        names = [x.attr if isinstance(x, _ast.Attribute) else x.id for x in _ast.walk(node)
                 if isinstance(x, (_ast.Attribute, _ast.Name)) and (isinstance(x, _ast.Name) or x.attr.startswith("O_"))]
        names = [x for x in names if x != "os"]
        read_only = {"O_RDONLY", "O_CLOEXEC", "O_NONBLOCK", "O_NOFOLLOW", "O_BINARY", "O_NOCTTY", "O_DIRECTORY",
                     "O_LARGEFILE", "O_NOATIME", "O_DIRECT", "O_SYNC", "O_DSYNC", "O_RSYNC", "O_ASYNC"}
        return not names or any(x not in read_only for x in names)

    def shell_text(self, v):
        if isinstance(v, tuple) and v[0] == "T":
            return " ".join(_shlex.quote(p) if p and not any(c in p for c in "\0\1") else p for p in (self.s(x) for x in v[1]))
        return self.s(v)

    def abs(self, p, env):
        """Absolute shape of a path value (files the code writes)."""
        c = env.get(_CWD) or "/workspace"
        return _norm(p if p.startswith(("/", _W)) else c.rstrip("/") + "/" + p)

    def call(self, n, env):
        T = _ast
        f = n.func
        recv, local, cls, selfv = None, None, None, ()
        nt = genv = part = None
        if isinstance(f, T.Name):
            b = env.get(f.id)
            if isinstance(b, tuple) and b[0] == "P":     # functools.partial(fn, *args)
                part, b = b, b[1]
            if isinstance(b, tuple) and b[0] == "F":
                local, genv = b[1], (b[2] if len(b) > 2 else None)
            if isinstance(b, tuple) and b[0] == "C":
                cls = b[1]
            if isinstance(b, tuple) and b[0] == "NT":
                nt = b[1]
            q = b[1] if isinstance(b, tuple) and b[0] == "M" else f.id
        elif isinstance(f, T.Attribute):
            recv = self.ev(f.value, env)
            q = recv[1] + "." + f.attr if isinstance(recv, tuple) and recv[0] == "M" else "." + f.attr
            if isinstance(recv, tuple) and recv[0] == "NSM":
                b = recv[1].get(f.attr)
                if isinstance(b, tuple) and b[0] == "F":
                    local, genv = b[1], (b[2] if len(b) > 2 else None)
                elif isinstance(b, tuple) and b[0] == "C":
                    cls = b[1]
            if isinstance(recv, tuple) and recv[0] in ("O", "C") and (recv[0] == "C" or self.objs[recv[1]][0] is not None):
                node = self.objs[recv[1]][0] if recv[0] == "O" else recv[1]
                local = self.method(node, f.attr)        # a method of a class defined in the code
                if local is not None:
                    decos = {d.id for d in local.decorator_list if isinstance(d, T.Name)}
                    # called through the class (W.save(W(), p)) the first argument
                    # is the instance itself; a classmethod gets the class
                    selfv = () if "staticmethod" in decos else (recv,) if recv[0] == "O" or "classmethod" in decos else ()
        else:
            fv = self.ev(f, env)
            local = fv[1] if isinstance(fv, tuple) and fv[0] == "F" else None
            q = ""
            if isinstance(fv, tuple) and fv[0] == "GA":    # getattr(obj, "save")(...) is obj.save(...)
                recv = fv[1]
                q = recv[1] + "." + fv[2] if isinstance(recv, tuple) and recv[0] == "M" else "." + fv[2]
        args = []
        for a in n.args:
            if isinstance(a, T.Starred):
                v = self.ev(a.value, env)
                args.extend(v[1] if isinstance(v, tuple) and v[0] == "T" else [self.elem(v, env)])
            else:
                args.append(self.ev(a, env))
        kw = {}
        for k in n.keywords:
            v = self.ev(k.value, env)
            if k.arg is None:
                if isinstance(v, tuple) and v[0] == "D":
                    kw.update({kk: vv for kk, vv in v[1].items() if isinstance(kk, str)})
            else:
                kw[k.arg] = v
        if part is not None:
            args, kw = list(part[2]) + args, dict(part[3], **kw)
        if local is not None:
            return self.invoke(local, list(selfv) + args, kw, env, genv)
        if cls is not None:
            oid = len(self.objs)
            self.objs[oid] = (cls, {})
            init = self.method(cls, "__init__")
            if init is not None:
                self.invoke(init, [("O", oid)] + args, kw, env)
            else:                                        # dataclass / NamedTuple: fields in the order they are declared
                fields = [x.target.id for x in cls.body if isinstance(x, T.AnnAssign) and isinstance(x.target, T.Name)]
                self.objs[oid][1].update(zip(fields, args))
                self.objs[oid][1].update({k: v for k, v in kw.items() if k in fields})
            return ("O", oid)
        if nt is not None:                               # an instance of a collections.namedtuple
            oid = len(self.objs)
            self.objs[oid] = (None, dict(zip(nt, args)))
            self.objs[oid][1].update({k: v for k, v in kw.items() if k in nt})
            return ("O", oid)
        last = q.rsplit(".", 1)[-1]
        mod = q[:-len(last) - 1] if "." in q else ""
        if isinstance(f, T.Attribute) and isinstance(f.value, T.Name) and isinstance(recv, tuple) and recv[0] in ("L", "T") \
                and last in ("append", "extend", "insert", "add") and args:
            new = args[-1] if last != "extend" else self.elem(args[-1], env)
            env[f.value.id] = ("L", self.pick([self.elem(recv, env), new], env) if recv[1] else new)
            return _NP
        if isinstance(f, T.Attribute) and isinstance(f.value, T.Name) and isinstance(recv, tuple) and recv[0] in ("L", "T") \
                and last in ("reverse", "sort", "remove", "pop", "clear", "discard", "popleft", "rotate"):
            # the order / contents changed - a literal list of names stays exact when
            # the change is (reverse, sort, remove a known name), else its elements are in no known order
            el = list(recv[1]) if recv[0] == "T" and all(isinstance(x, str) and not isinstance(x, _Alt) and not _wild(x)
                                                          for x in recv[1]) else None
            if el is not None and last == "reverse" and not args:
                env[f.value.id] = ("T", el[::-1])
            elif el is not None and last == "sort" and not args and not kw:
                env[f.value.id] = ("T", sorted(el))
            elif el is not None and last == "remove" and args and isinstance(args[0], str) and args[0] in el:
                el.remove(args[0])
                env[f.value.id] = ("T", el)
            elif last != "clear":
                env[f.value.id] = ("L", self.elem(recv, env))
            else:
                env[f.value.id] = ("T", [])
            return self.elem(recv, env) if last in ("pop", "popleft") else _NP
        if isinstance(f, T.Attribute) and isinstance(f.value, T.Name) and isinstance(recv, tuple) and recv[0] == "D" \
                and last in ("update", "setdefault", "__setitem__"):
            d = dict(recv[1])                            # cfg.update(out="map.png") / cfg.update({...})
            if last == "update":
                for a in args[:1]:
                    if isinstance(a, tuple) and a[0] == "D":
                        d.update(a[1])
                    else:
                        d[None] = self.pick([d.get(None, _NP), self.elem(a, env)], env)
                d.update(kw)
            elif args and isinstance(args[0], str) and args[0] not in d:
                d[args[0]] = args[1] if len(args) > 1 else _NP
            elif last == "__setitem__" and len(args) > 1 and isinstance(args[0], str):
                d[args[0]] = args[1]
            env[f.value.id] = ("D", d)
            if last == "setdefault":
                return d.get(args[0], _W) if args and isinstance(args[0], str) else _W
            return _NP
        self.sink(n, q, last, mod, recv, args, kw, env)
        return self.alt(self.result(n, q, last, mod, recv, args, kw, env), recv, *args, *kw.values())

    def sink(self, n, q, last, mod, recv, args, kw, env):
        A = lambda i, *names: args[i] if len(args) > i else next((kw[k] for k in names if k in kw), None)
        method = q.startswith(".")
        pathlike = isinstance(recv, str)
        # links made by the code (aliases of a material, _Trace.provenance); with
        # nolink the link itself is not counted as a write
        link = None
        if mod in ("os", "posix") and last in ("symlink", "link") and len(args) + len(kw) >= 2:
            link = (A(0, "src"), A(1, "dst"))
        elif method and last in ("symlink_to", "hardlink_to") and pathlike and args:
            link = (args[0], recv)
        if link is not None:
            self.links.append((self.s(link[0]), self.s(link[1]), env.get(_CWD)))
        entry = self.nolink == "entry"                   # (removing / replacing a link to the file: _Trace.provenance)
        if method and last in _WRITE_METHODS and pathlike and not (self.nolink and link is not None) and \
                not (entry and last == "unlink"):
            self.note(recv, env)
        if mod in ("pathlib.Path", "pathlib.PurePath", "Path") and last in _WRITE_METHODS:
            self.note(A(0, "self"), env)
        if last in ("remove", "unlink") and mod in ("os", "posix") and not entry:
            self.note(A(0, "path"), env)
        if q == "shutil.rmtree":
            d = A(0, "path")
            if isinstance(d, str):
                self.note(d.rstrip("/") + "/" + _W, env)
        if q in ("open", "io.open", "codecs.open", "gzip.open", "bz2.open", "lzma.open", "io.FileIO", "FileIO",
                 "builtins.open") or (last == "FileIO" and mod in ("io", "_io")):
            if self.mode_writes(A(1, "mode"), "r"):
                self.note(A(0, "file", "filename"), env)
        if q == "os.open" and self.os_open_writes(n.args[1] if len(n.args) > 1 else
                                                  next((k.value for k in n.keywords if k.arg == "flags"), None)):
            self.note(A(0, "path"), env)
        if last == "memmap" and mod in ("numpy", "np") and self.mode_writes(A(2, "mode"), "r+"):
            self.note(A(0, "filename"), env)
        if (last == "ZipFile" or q in ("tarfile.open", "tarfile.TarFile")) and self.mode_writes(A(1, "mode"), "r"):
            self.note(A(0, "file", "name"), env)
        if method and last == "open" and pathlike and self.mode_writes(A(0, "mode"), "r"):
            self.note(recv, env)
        # arr.dump("f") (numpy pickles the array to the file; json / pickle .dump(obj, fp)
        # are module functions with the object first) and logging's log files
        if method and last == "dump" and len(args) == 1 and not kw and isinstance(args[0], str):
            self.note(args[0], env)
        if q == "logging.basicConfig" and "filename" in kw:
            self.note(kw["filename"], env)
        if mod.startswith("logging") and last in ("FileHandler", "RotatingFileHandler", "TimedRotatingFileHandler",
                                                  "WatchedFileHandler"):
            self.note(A(0, "filename"), env)
        if last in _SAVE_CALLS and (args or kw):
            if q in ("torch.save", "joblib.dump") or last in ("urlretrieve", "save_image"):
                tgt = A(1, "f", "filename")
            elif mod in ("numpy", "np"):                 # np.savez(path, t=..., f=...): keywords are arrays
                tgt = A(0, "file", "fname")
            elif args and isinstance(args[0], tuple) and args[0][0] == "I" and len(args) > 1:
                tgt = args[1]                            # Image.Image.save(im, path)
            else:
                tgt = next((kw[k] for k in ("fp", "fname", "filename", "uri", "file", "path", "fid", "filepath")
                            if k in kw), args[0] if args else kw.get("f"))
            if mod in ("numpy", "np") and last in ("save", "savez", "savez_compressed") and isinstance(tgt, str):
                ext = ".npy" if last == "save" else ".npz"   # numpy adds the extension when it is missing
                tgt = tgt if tgt.endswith(ext) else tgt + ext
            self.note(tgt, env)
        if mod == "shutil" and last in ("copy", "copy2", "copyfile", "move", "copytree"):
            src, dst = A(0, "src"), A(1, "dst")
            dst = _W if dst is _NP else dst
            if isinstance(dst, str):
                if last == "copytree":
                    self.note(dst.rstrip("/") + "/" + _W, env)
                elif not (last != "move" and isinstance(src, str) and _W not in src and _D not in src
                          and self.lvl(src, env) == 2 and not isinstance(src, _Alt)):
                    self.note(dst, env)
                    if last != "copyfile":
                        self.note(dst.rstrip("/") + "/" + _basename(self.s(src)), env)
            if last == "move":
                self.note(src, env)
        if mod in ("os", "posix") and last in ("rename", "replace", "renames") and not entry:
            self.note(A(0, "src"), env)
            self.note(A(1, "dst"), env)
        if mod in ("os", "posix") and last in ("symlink", "link") and not self.nolink:
            self.note(A(1, "dst"), env)
        if method and last in ("rename", "replace") and len(args) == 1 and not kw and pathlike and not entry:
            self.note(recv, env)
            self.note(args[0], env)
        if method and last == "extractall" and isinstance(recv, tuple) and recv[0] == "A" or q == "shutil.unpack_archive":
            dest = A(0, "path") if method else A(1, "extract_dir")
            dest = dest if isinstance(dest, str) else "."
            arc = recv[1] if method else A(0, "filename")
            names = self.members(arc, env.get(_CWD)) if self.members and isinstance(arc, str) else None
            for m in names if names is not None else [_W]:
                self.note(_join([dest, m]), env)
        if method and last == "extract" and isinstance(recv, tuple) and recv[0] == "A":
            self.note(_join([self.s(A(1, "path")) if A(1, "path") is not None else ".", self.s(A(0, "member"))]), env)
        if mod in ("os", "posix") and _re.fullmatch(r"exec[lv]p?e?|spawn[lv]p?e?|posix_spawnp?", last) and args:
            av = args[1:] if last.startswith(("exec", "posix")) else args[2:]   # os.execvp(file, argv) / spawnv(mode, file, argv)
            if len(av) == 1 and isinstance(av[0], tuple) and av[0][0] == "T":
                av = list(av[0][1])
            args, kw, q, mod, last = [("T", list(av))], {}, "os.system", "os", "system"
        if (q in ("os.system", "os.popen") or mod == "subprocess" and last in _SHELL_CALLS) and (args or kw):
            cmd = A(0, "args", "cmd", "command")
            text = self.shell_text(cmd)
            cwd = kw.get("cwd")
            c = env.get(_CWD)
            if isinstance(cwd, str):
                c = cwd if cwd.startswith(("/", _W)) else _join([c, cwd])
            if isinstance(c, str) and not c.startswith("/"):
                c = _W
            # the command text is walked like a shell step (python -c / scripts the
            # code wrote just before included); the environment it passes is followed
            envd = dict(self.environ)
            e2 = kw.get("env")
            if isinstance(e2, tuple) and e2[0] == "D":
                envd.update({k: (v,) if isinstance(v, str) else (_W,) for k, v in e2[1].items() if isinstance(k, str)})
            res = lambda p: (self.files[p] if isinstance(self.files[p], str) else None) if p in self.files else \
                self.resolve(p) if self.resolve else None  # noqa: E731
            res.hint = getattr(self.resolve, "hint", None)
            walk = _ShWalk(res).walk(text, c, {k: tuple(v) for k, v in envd.items()})
            lv = _sh_level(walk, self.base, self.rel, self.members, res)
            if not walk.complete and _name_in(text, self.base):
                lv = 2
            if lv:
                if lv > self.level:
                    self.level = lv
                    if lv == 2:
                        raise _Found
        if last in ("dump",) and mod in ("json", "yaml", "pickle", "toml") and len(args) > 1:
            fh = args[1]                                 # json.dump(obj, open(p, "w")): read back later in the code
            if isinstance(fh, tuple) and fh[0] == "H" and isinstance(fh[1], str):
                self.files[self.abs(fh[1], env)] = ("V", args[0])
        if method and last in ("write", "write_text") and args:
            p = recv[1] if isinstance(recv, tuple) and recv[0] == "H" else recv if pathlike else None
            if isinstance(p, str):
                v = args[0]
                self.files[self.abs(p, env)] = ("V", v[1]) if isinstance(v, tuple) and v[0] == "J" else v
        if q in ("exec", "eval", "runpy.run_path") and args and isinstance(args[0], tuple) and args[0][0] == "R" \
                or q == "runpy.run_path" and args and isinstance(args[0], str):
            p = args[0][1] if isinstance(args[0], tuple) else args[0]   # exec(open("fix.py").read()) / runpy.run_path
            got = self.files.get(self.abs(p, env)) if isinstance(p, str) else None
            text = got if isinstance(got, str) else self.resolve(self.abs(p, env)) if isinstance(p, str) and self.resolve else None
            if isinstance(text, str):
                args = [text] + list(args[1:])
                q = "exec"
            else:
                self.unknown_code([self.abs(p, env)] if isinstance(p, str) else [], env)   # code whose text is not known
        if q == "exec" and args and not (isinstance(args[0], str) and not _wild(args[0])):
            self.note(_W, env)                           # code built at run time may write anything (level 1)
        if q in ("exec", "eval") and args and isinstance(args[0], str) and _W not in args[0] and _D not in args[0]:
            lv = _py_scan(args[0], self.base, self.rel, env.get(_CWD), self.members)
            lv = 2 if lv is None and _name_in(args[0], self.base) else lv or 0
            if lv > self.level:
                self.level = lv
                if lv == 2:
                    raise _Found
        if q == "setattr" and len(args) >= 3:          # setattr(o, "name", v) is o.name = v
            nm = args[1] if isinstance(args[1], str) and not isinstance(args[1], _Alt) and not _wild(args[1]) else None
            self.set_attr(args[0], nm, args[2], env)
        if q == "os.chdir":
            d = A(0, "path")
            d = d if isinstance(d, str) else _W
            env[_CWD] = d if d.startswith(("/", _W)) else _join([env.get(_CWD) or "/workspace", d])

    def unknown_code(self, paths, env):
        """Code whose text is not known runs: an unknown write (1), 2 when what is known of that code (the
        texts earlier steps wrote into it, resolve.hint) names the file or lists files."""
        hint = getattr(self.resolve, "hint", None)
        text = "\n".join(hint(p) or "" for p in paths if isinstance(p, str) and not _wild(p)) if hint is not None else ""
        if text and (_name_in(text, self.base) or _MAY_NAME.search(text)):
            self.level = 2
            raise _Found
        self.note(_W, env)

    def result(self, n, q, last, mod, recv, args, kw, env):
        A = lambda i, *names: args[i] if len(args) > i else next((kw[k] for k in names if k in kw), None)
        method = q.startswith(".")
        s = self.s
        # dynamic imports, contextlib.chdir, functools.partial, map over a module
        # function, sys.path entries, textwrap.dedent, exact str.split / partition / re.sub of known strings, values read
        # from files (a JSON file an earlier step wrote with a known text is read; any other file's data is a listing)
        if (last == "__import__" and mod in ("", "builtins") or q == "importlib.import_module") and args \
                and isinstance(args[0], str) and _re.fullmatch(r"[\w.]+", args[0]):
            ns = self.module(args[0], env) if "." not in args[0] else None
            if ns is not None:
                return ("NSM", ns)
            return ("M", args[0] if q == "importlib.import_module" else args[0].split(".")[0])
        # a module loaded from its file - spec_from_file_location + module_from_spec
        # (+ spec.loader.exec_module), SourceFileLoader(name, path).load_module(): the file's top level runs (at
        # module_from_spec / load_module; tradeoff: also when exec_module is never called)
        if q in ("importlib.util.spec_from_file_location", "importlib.machinery.SourceFileLoader") and len(args) > 1:
            return ("SPEC", self.abs(args[1], env) if isinstance(args[1], str) and not _wild(args[1]) else None)
        if (q == "importlib.util.module_from_spec" and args and isinstance(args[0], tuple) and args[0][0] == "SPEC" or
                method and last == "load_module" and isinstance(recv, tuple) and recv[0] == "SPEC"):
            sp = args[0] if q == "importlib.util.module_from_spec" else recv
            ns = self.module_file(sp[1], env) if sp[1] else None
            if ns is None and not sp[1]:
                self.note(_W, env)                       # a module file whose path is not known: unknown code
            return ("NSM", ns) if ns is not None else _NP
        if last == "cast" and mod in ("", "typing") and len(args) == 2:
            return args[1]                               # typing.cast(T, v) is v
        if q == "contextlib.chdir" and args:
            return ("CD", args[0] if isinstance(args[0], str) else _W)
        if q == "functools.partial" and args and isinstance(args[0], tuple) and args[0][0] in ("M", "F"):
            return ("P", args[0], list(args[1:]), dict(kw))
        if last == "map" and not method and len(args) > 1 and isinstance(args[0], tuple) and args[0][0] == "M":
            fq = args[0][1]
            fl = fq.rsplit(".", 1)[-1]
            el = [self.elem(a, env) for a in args[1:]]
            self.sink(n, fq, fl, fq[:-len(fl) - 1] if "." in fq else "", None, el, {}, env)
            return ("L", self.result(n, fq, fl, fq[:-len(fl) - 1] if "." in fq else "", None, el, {}, env))
        if q == "atexit.register" and args and isinstance(args[0], tuple) and args[0][0] in ("M", "F"):
            # atexit.register(fn, *args): fn(*args) runs when the program ends
            if args[0][0] == "F":
                self.invoke(args[0][1], list(args[1:]), dict(kw), env, args[0][2] if len(args[0]) > 2 else None)
            else:
                fq = args[0][1]
                fl = fq.rsplit(".", 1)[-1]
                self.sink(n, fq, fl, fq[:-len(fl) - 1] if "." in fq else "", None, list(args[1:]), dict(kw), env)
            return args[0]
        if q in ("sys.path.insert", "sys.path.append") and args and isinstance(args[-1], str):
            self.sys_path.append(args[-1])
            return _NP
        if q == "textwrap.dedent" and args and isinstance(args[0], str) and not _wild(args[0]):
            import textwrap
            return textwrap.dedent(args[0])
        plain = isinstance(recv, str) and not isinstance(recv, _Alt) and not _wild(recv)
        if method and plain and last == "splitlines" and not args and not kw:
            return ("T", recv.splitlines())
        if method and plain and last in ("split", "rsplit", "partition", "rpartition") and \
                all(isinstance(a, str) and not _wild(a) or a is _NONE for a in args[:1]) and len(args) <= 2 and not kw:
            sep = args[0] if args and args[0] != _NONE else None
            if last in ("partition", "rpartition"):
                return ("T", list(getattr(recv, last)(sep))) if sep else _NP
            if len(args) == 2:
                n2 = self.const_int(n.args[1]) if isinstance(n, _ast.Call) and len(n.args) > 1 else None
                return ("T", getattr(recv, last)(sep, n2)) if n2 is not None else ("L", _W)
            return ("T", getattr(recv, last)(sep))
        if q == "re.sub" and len(args) >= 3 and all(isinstance(a, str) and not isinstance(a, _Alt) and not _wild(a)
                                                     for a in args[:3]) and len(args) == 3 and not kw:
            pat, repl = args[0], args[1]
            lit = _re.sub(r"\\([.\-_/])", r"\1", pat)
            if not _re.search(r"[\\.^$*+?{}\[\]|()]", lit) and "\\" not in repl:
                return args[2].replace(lit, repl) if lit else _NP
        if mod == "json" and last in ("load", "loads") or q in ("yaml.safe_load", "yaml.load", "pickle.load",
                                                                 "tomllib.load", "toml.load"):
            src = args[0] if args else None
            p = src[1] if isinstance(src, tuple) and src[0] in ("H", "R") else None
            got = self.files.get(self.abs(p, env)) if isinstance(p, str) else None
            if isinstance(got, tuple) and got[0] == "V":
                return got[1]
            text = got if isinstance(got, str) else self.resolve(self.abs(p, env)) \
                if isinstance(p, str) and not _wild(p) and self.resolve else None
            if mod == "json" and isinstance(text, str):
                try:
                    return _json_value(_json.loads(text))
                except (ValueError, RecursionError):
                    pass
            self.lists = True
            return _NP
        if mod in ("csv", "pandas", "pd", "numpy", "np") and last in ("reader", "DictReader", "read_csv", "read_excel",
                                                                     "read_json", "read_table", "loadtxt", "genfromtxt") \
                or q in ("sys.stdin.read", "sys.stdin.readlines", "fileinput.input") \
                or method and isinstance(recv, tuple) and recv[0] == "H" and last in ("readlines", "readline"):
            self.lists = True                            # names in a file: a listing
            return ("L", _W) if last in ("readlines", "reader", "DictReader") else _NP
        if last == "compile" and not method and args and isinstance(args[0], tuple) and args[0][0] == "R":
            return args[0]                               # exec(compile(open("fix.py").read(), ...))
        if method and isinstance(recv, tuple) and recv[0] in ("R", "RD"):
            # a file's text: known (the code or an earlier step wrote it) - its str methods are exact; else data from that
            # file ("RD": used as a name it may be any file - a listing; exec'd it is unknown code)
            p = recv[1]
            got = self.files.get(self.abs(p, env)) if recv[0] == "R" and isinstance(p, str) else None
            text = got if isinstance(got, str) else self.resolve(self.abs(p, env)) \
                if recv[0] == "R" and isinstance(p, str) and not _wild(p) and self.resolve else None
            if isinstance(text, str):
                return self.result(n, q, last, mod, text, args, kw, env)
            if last in ("split", "rsplit", "splitlines"):
                return ("L", ("RD", p))
            if last in ("partition", "rpartition"):
                return ("T", [("RD", p)] * 3)
            if last in ("strip", "rstrip", "lstrip", "lower", "upper", "replace", "casefold", "decode", "encode", "format",
                        "removeprefix", "removesuffix"):
                return ("RD", p)
            return _NP
        # more ways to build a path (relpath / relative_to, format_map, string.Template,
        # namedtuple fields, argparse arguments, itertools, a JSON file the code wrote itself, environment defaults)
        if last == "relpath" and mod in ("os.path", "posixpath") and args:
            p, start = s(args[0]), A(1, "start")
            if start is None:
                return p                                 # relative to the cwd: the same file
            st_ = self.abs(s(start), env)
            ap = self.abs(p, env)
            if ap.startswith(st_.rstrip("/") + "/"):
                return ap[len(st_.rstrip("/")) + 1:]
            return _W
        if method and last == "relative_to" and isinstance(recv, str) and args:
            st_ = self.abs(s(args[0]), env)
            ap = self.abs(recv, env)
            return ap[len(st_.rstrip("/")) + 1:] if ap.startswith(st_.rstrip("/") + "/") else _W
        if method and last == "format_map" and isinstance(recv, str) and args:
            d = args[0][1] if isinstance(args[0], tuple) and args[0][0] == "D" else {}
            return self.result(n, q[:-len("format_map")] + "format", "format", mod, recv, [],
                               {k: v for k, v in d.items() if isinstance(k, str)}, env)
        if last == "Template" and mod in ("", "string") and args and isinstance(args[0], str):
            return ("TPL", args[0])
        if method and isinstance(recv, tuple) and recv[0] == "TPL" and last in ("substitute", "safe_substitute"):
            d = dict(args[0][1]) if args and isinstance(args[0], tuple) and args[0][0] == "D" else {}
            d.update(kw)
            return _re.sub(r"\$(?:\{(\w+)\}|(\w+)|(\$))", lambda m: "$" if m.group(3) else s(d.get(m.group(1) or m.group(2), _W)),
                           recv[1])
        if last == "namedtuple" and mod in ("", "collections") and len(args) > 1:
            fl = args[1]
            names = fl.replace(",", " ").split() if isinstance(fl, str) else \
                [x for x in fl[1] if isinstance(x, str)] if isinstance(fl, tuple) and fl[0] == "T" else []
            return ("NT", names)
        if last == "ArgumentParser" and mod in ("", "argparse"):
            oid = len(self.parsers)
            self.parsers[oid] = []
            return ("AP", oid)
        if method and isinstance(recv, tuple) and recv[0] == "AP":
            return self.argparse(recv[1], last, args, kw, env)
        if last == "vars" and not method and args and isinstance(args[0], tuple) and args[0][0] == "NS":
            return ("D", dict(args[0][1]))
        if mod == "itertools" or last in ("chain", "from_iterable") and mod.endswith("itertools.chain"):
            if last in ("chain", "zip_longest", "islice", "cycle", "takewhile", "dropwhile", "filterfalse", "compress",
                        "accumulate", "repeat", "tee", "pairwise", "from_iterable"):
                its = args if last == "chain" else args[1:] if last in ("takewhile", "dropwhile", "filterfalse") else args[:1]
                el = [self.elem(a, env) for a in its]
                if last == "from_iterable":
                    el = [self.elem(x, env) for x in el]
                if last in ("zip_longest", "pairwise"):
                    return ("L", ("T", el if last == "zip_longest" else el * 2))
                return ("L", self.pick(el, env) if el else _W)
            if last in ("product", "permutations", "combinations", "combinations_with_replacement"):
                return ("L", ("T", [self.elem(a, env) for a in args] or [_W]))
        if mod == "json" and last == "dumps" and args:
            return ("J", args[0])
        if last == "compile" and not method and mod in ("", "builtins") and args and isinstance(args[0], str):
            return args[0]                               # a code object stands for its text (exec(compile(src, ...)))
        if method and last in ("read_text", "read") and (isinstance(recv, str) or isinstance(recv, tuple) and recv[0] == "H"):
            return ("R", recv if isinstance(recv, str) else recv[1])
        if q in ("os.environ.get", "os.getenv", "os.environ.setdefault") or last == "getenv" and mod in ("", "os"):
            key, default = A(0, "key"), A(1, "default")
            if isinstance(key, str) and key in self.environ:
                alts = list(self.environ[key])
                return self.pick([v for v in alts if v is not None] + ([default if default is not None else _W]
                                                                       if None in alts else []), env)
            # an environment variable the command did not set is unset in the exec server: the default is used
            return default if default is not None else _W
        if q in ("glob.glob", "glob.iglob", "os.listdir", "os.scandir", "os.walk", "fnmatch.filter", "shutil.copytree",
                 "shutil.unpack_archive") or method and last in ("glob", "rglob", "iterdir", "namelist", "getnames",
                                                                 "getmembers", "infolist", "extractall"):
            self.lists = True                            # the code lists files: an unknown name may be any of them
        if last in ("Path", "PurePath", "PosixPath", "PurePosixPath") and mod in ("", "pathlib"):
            return _join([s(a) for a in args]) if args else "."
        if last == "join" and not method and mod in ("", "os.path", "posixpath", "path"):
            return _join([s(a) for a in args]) if args else _W
        if method and last == "joinpath" and isinstance(recv, str):
            return _join([recv] + [s(a) for a in args])
        if method and last == "join" and isinstance(recv, str):
            seq = args[0] if args else _W
            if isinstance(seq, tuple) and seq[0] == "T":
                return recv.join(s(x) for x in seq[1])
            return _W
        if last in ("str", "fspath", "abspath", "realpath", "normpath", "expanduser", "expandvars", "normcase") \
                and mod in ("", "os", "os.path", "posixpath") and args:
            if last == "expanduser" and isinstance(args[0], str) and args[0].startswith("~"):
                return "/root" + args[0][1:]
            return s(args[0])
        if last in ("basename", "dirname") and mod in ("os.path", "posixpath", "") and args:
            p = s(args[0])
            return _basename(p) if last == "basename" else _dirname(p)
        if last == "splitext" and mod in ("os.path", "posixpath", "") and args:
            return ("T", list(_splitext(s(args[0]))))
        if last == "split" and mod in ("os.path", "posixpath") and args:
            p = s(args[0])
            return ("T", [_dirname(p), _basename(p)])
        if q in ("os.getcwd", "pathlib.Path.cwd", "Path.cwd", "os.getcwdb"):
            return env.get(_CWD) or _W
        if q in ("pathlib.Path.home", "Path.home"):
            return "/root"
        if q == "tempfile.gettempdir":
            return "/tmp"
        if mod == "tempfile" and last in ("mkdtemp", "mktemp", "mkstemp", "NamedTemporaryFile", "TemporaryDirectory",
                                          "TemporaryFile", "SpooledTemporaryFile"):
            d = kw.get("dir")
            p = _join([d if isinstance(d, str) else "/tmp", s(kw.get("prefix", "tmp")) + _W + s(kw.get("suffix", ""))])
            return {"mkdtemp": p, "mktemp": p, "mkstemp": ("T", [_NUM, p]), "TemporaryDirectory": ("TD", p)}.get(last, ("H", p))
        if q in ("open", "io.open", "codecs.open", "gzip.open", "bz2.open", "lzma.open") or last == "FileIO":
            return ("H", A(0, "file", "filename"))
        if last in ("BytesIO", "StringIO"):
            return ("H", None)
        if last == "ZipFile" or q in ("tarfile.open", "tarfile.TarFile"):
            return ("A", A(0, "file", "name"))
        if q.endswith("Image.open"):
            p = A(0, "fp", "filename")
            return ("I", p if isinstance(p, str) else None)
        # tradeoff: a listing element is the pattern with wildcards; the files that exist are not
        # looked up, so glob("*.jpg") + f.replace(".jpg", ".png") may be the file (as it is when map.jpg exists)
        if q in ("glob.glob", "glob.iglob", "glob") and args:
            root = kw.get("root_dir")
            pat = _glob_shape(s(args[0]))
            return ("L", _join([root, pat]) if isinstance(root, str) else pat)
        if method and last in ("glob", "rglob") and isinstance(recv, str) and args:
            pat = _glob_shape(s(args[0]))
            return ("L", _join([recv, (_W + "/" if last == "rglob" else "") + pat]))
        if method and last == "iterdir" and isinstance(recv, str):
            return ("L", _join([recv, _W]))
        if q in ("os.listdir",):
            return ("L", _W)
        if q in ("os.scandir",):
            d = A(0, "path")
            return ("L", _join([d if isinstance(d, str) else ".", _W]))
        if q == "os.walk":
            d = A(0, "top")
            d = d if isinstance(d, str) else _W
            return ("L", ("T", [_join([d, _W]), ("L", _W), ("L", _W)]))
        if last in ("sorted", "list", "tuple", "set", "reversed", "iter", "frozenset", "tqdm", "natsorted", "deque") \
                and (not method or last == "tqdm"):
            if not args:
                return ("T", [])
            a = args[0]
            if isinstance(a, tuple) and a[0] == "T" and last in ("list", "tuple", "sorted", "reversed", "set"):
                # the order of the result: reversed, sorted (names known exactly, no key), else not
                # known (sorted(key=...), a set)
                plain = all(isinstance(x, str) and not isinstance(x, _Alt) and not _wild(x) for x in a[1])
                if last == "reversed":
                    return ("T", a[1][::-1])
                if last == "sorted" and not kw and plain:
                    return ("T", sorted(a[1]))
                if last in ("sorted", "set"):
                    return ("L", self.elem(a, env)) if a[1] else ("T", [])
                return a
            return ("L", self.elem(a, env))
        if last == "enumerate" and not method and args:
            return ("L", ("T", [_NUM, self.elem(args[0], env)]))
        if last == "zip" and not method:
            return ("L", ("T", [self.elem(a, env) for a in args]))
        if last == "filter" and not method and len(args) > 1:
            return ("L", self.elem(args[1], env))
        if last == "map" and not method and len(args) > 1:
            fn = args[0]
            if isinstance(fn, tuple) and fn[0] == "F":
                return ("L", self.invoke(fn[1], [self.elem(a, env) for a in args[1:]], {}, env))
            return ("L", _W)
        if last in ("max", "min") and not method:
            if len(args) == 1:
                return self.elem(args[0], env) if isinstance(args[0], tuple) else _NUM
            return self.pick(args, env) if any(isinstance(a, str) for a in args) else _NUM
        if last == "next" and not method and args:
            return self.elem(args[0], env)
        if last in ("choice",) and args:
            return self.elem(args[0], env)
        if method and last in ("pop", "popleft") and isinstance(recv, tuple):
            if recv[0] == "D":
                return recv[1].get(args[0], _W) if args and isinstance(args[0], str) else self.pick(list(recv[1].values()), env)
            return self.elem(recv, env)
        if last == "getattr" and not method and len(args) > 1 and isinstance(args[1], str) and _W not in args[1]:
            return ("GA", args[0], args[1])
        if last in ("len", "int", "float", "round", "abs", "sum", "ord", "hash", "divmod") and not method:
            return _NUM
        if last == "range" and not method:
            return ("L", _NUM)
        if last in ("input", "getenv") or q in ("os.environ.get", "os.getenv"):
            return _W
        if last == "dict" and not method:
            return ("D", dict(kw))
        if method and isinstance(recv, tuple) and recv[0] == "D":
            d = recv[1]
            if last == "get":
                key = args[0] if args else None
                if isinstance(key, str) and key in d:
                    return d[key]
                alts = ([d[None]] if None in d else []) + ([args[1]] if len(args) > 1 else [])
                if not isinstance(key, str) or _W in key:
                    alts += list(d.values())
                return self.pick(alts, env) if alts else _NP
            if last == "items":
                return ("L", ("T", [self.pick([k for k in d if isinstance(k, str)], env) if d else _W,
                                    self.pick(list(d.values()), env) if d else _W]))
            if last == "values":
                return ("L", self.pick(list(d.values()), env) if d else _W)
            if last == "keys":
                return ("L", self.pick([k for k in d if isinstance(k, str)], env) if d else _W)
            if last == "copy":
                return recv
            if last == "setdefault" and args:
                return d.get(args[0], args[1] if len(args) > 1 else _W) if isinstance(args[0], str) else _W
            return _NP
        if method and isinstance(recv, tuple) and recv[0] in ("L", "T"):
            if last == "copy":
                return recv
            if last in ("index", "count"):
                return _NUM
            return _NP
        if method and isinstance(recv, tuple) and recv[0] == "A":
            if last in ("namelist", "getnames"):
                return ("L", _W)
            if last == "open":
                return ("H", None)
            return _NP
        if method and isinstance(recv, str):
            if last in ("resolve", "absolute", "expanduser", "as_posix", "__fspath__", "__str__", "strip", "rstrip", "lstrip",
                        "lower", "upper", "casefold"):
                if last in ("strip", "rstrip", "lstrip") and args and isinstance(args[0], str) and _W not in recv:
                    return getattr(recv, last)(args[0])
                if last in ("lower", "upper", "casefold"):
                    return getattr(recv, last)() if not _wild(recv) else _W
                return recv
            if last == "with_name" and args:
                d = _dirname(recv)
                return (d + "/" if d else "") + s(args[0])
            if last == "with_suffix" and args:
                return _splitext(recv)[0] + s(args[0])
            if last == "with_stem" and args:
                d, ext = _dirname(recv), _splitext(recv)[1]
                return (d + "/" if d else "") + s(args[0]) + ext
            if last == "replace" and len(args) >= 2 and isinstance(args[0], str) and args[0] and not _wild(args[0]):
                a, b = args[0], s(args[1])
                out = recv.replace(a, b)
                if _wild(recv) and out == recv and "/" not in a + b and b and not _wild(b) and a in self.base \
                        and b not in self.base:
                    # an unknown part holding `a` now holds b; one without `a` is not the file (whose name holds a):
                    # either way the last part of the result is not the file's name
                    d = _dirname(recv)
                    return (d + "/" if d else "") + _W + b + _W
                return out
            if last in ("removesuffix", "removeprefix") and args and isinstance(args[0], str):
                return getattr(recv, last)(args[0])
            if recv == _W:
                return _W
            if last == "format":
                pos = list(args)
                def fill(m):
                    field, spec = m.group(1), m.group(2) or ""
                    if field == "" or field.isdigit():
                        v = (args[int(field)] if field.isdigit() and int(field) < len(args) else pos.pop(0) if pos else _W)
                    else:
                        v = kw.get(field.split(".")[0].split("[")[0], _W)
                    return _D if v is _NUM or _re.fullmatch(r".*[dfFeEgGxXobn%]|0\d+", spec) else s(v)
                return _re.sub(r"\{([^{}:!]*)(?:![rsa])?(?::([^{}]*))?\}", fill, recv.replace("{{", "\2").replace("}}", "\3")) \
                    .replace("\2", "{").replace("\3", "}")
            if last in ("split", "rsplit", "splitlines"):
                return ("L", _W)
            if last in ("partition", "rpartition"):
                return ("T", [_W, _W, _W])
            if last in ("zfill", "ljust", "rjust", "center", "title", "capitalize", "swapcase", "translate", "expandtabs",
                        "relative_to", "encode", "decode"):
                return _W
            return _NP
        if method and recv == _W:
            return _W
        # the result of a call the analysis does not model (an imported helper, pd.read_csv, re.sub ...) is an object that
        # is not known to be a path: concatenated into a path it is an unknown part; used itself as the destination of a
        # write it is an unknown path
        return _NP

    @staticmethod
    def method(cls, name):
        return next((x for x in cls.body if isinstance(x, (_ast.FunctionDef, _ast.AsyncFunctionDef)) and x.name == name), None)

    def invoke(self, node, args, kw, env, genv=None):
        """A call of a function defined in the code: its body with the parameters bound to the arguments (memoised on the
        arguments, the values of the names the body reads, the working directory and the instances' attributes). genv:
        the globals of a function of a module the run wrote."""
        free = self.freecache.get(id(node))
        if free is None:
            free = self.freecache[id(node)] = sorted({x.id for x in _ast.walk(node) if isinstance(x, _ast.Name)
                                                      and isinstance(x.ctx, _ast.Load)})
        key = (id(node), repr(args), repr(sorted(kw.items())), repr([(x, env[x]) for x in free if x in env]),
               env.get(_CWD), repr({k: v[1] for k, v in self.objs.items()}), repr(self.defaults.get(id(node))),
               repr(self.clsattrs))
        if key in self.memo:
            ret, effects, ys = self.memo[key]
            env.update(effects)
            self.yields.extend(ys)
            return ret
        if len(self.stack) >= self.MAX_DEPTH:
            return _W
        self.called.add(id(node))
        fenv = dict(env) if genv is None else dict(genv, **{_CWD: env.get(_CWD)})
        a = node.args
        params = a.posonlyargs + a.args
        given = self.defaults.get(id(node))           # evaluated when it was defined (else here, as before)
        dvals = given[0] if given else [self.ev(d, env) for d in a.defaults]
        kvals = given[1] if given else [self.ev(d, env) if d is not None else None for d in a.kw_defaults]
        defaults = [None] * (len(params) - len(dvals)) + [("v", v) for v in dvals]
        names = {p.arg for p in params + a.kwonlyargs}
        for i, p in enumerate(params):
            fenv[p.arg] = args[i] if i < len(args) else kw[p.arg] if p.arg in kw else \
                defaults[i][1] if defaults[i] is not None else _W
        for p, d, v in zip(a.kwonlyargs, a.kw_defaults, kvals):
            fenv[p.arg] = kw[p.arg] if p.arg in kw else v if d is not None else _W
        if a.vararg:
            fenv[a.vararg.arg] = ("T", list(args[len(params):]))
        if a.kwarg:
            fenv[a.kwarg.arg] = ("D", {k: v for k, v in kw.items() if k not in names})
        self.stack.append(node)
        self.returns.append([])
        out, ymark = fenv, len(self.yields)
        try:
            if isinstance(node, _ast.Lambda):
                self.returns[-1].append(self.ev(node.body, fenv))
            else:
                out = self.block(node.body, fenv)
        finally:
            self.stack.pop()
            rets = self.returns.pop()
        ret = self.pick(rets, env) if rets else _NP
        if not isinstance(node, _ast.Lambda) and any(isinstance(x, (_ast.Yield, _ast.YieldFrom)) for x in _ast.walk(node)):
            ret = ("L", ret)
        # what the call leaves behind for its caller - `global` / `nonlocal` names it
        # assigns, containers of the caller it changes (cfg["out"] = ...), the working directory (os.chdir)
        local, decl = self.freecache.get(("local", id(node))) or (None, None)
        if local is None:
            body = node.body if isinstance(node.body, list) else [node.body]
            decl = frozenset(n for st in body for x in _ast.walk(st) if isinstance(x, (_ast.Global, _ast.Nonlocal))
                             for n in x.names)
            local = frozenset(
                {x.id for st in body for x in _ast.walk(st) if isinstance(x, _ast.Name) and isinstance(x.ctx, _ast.Store)}
                | names | ({a.vararg.arg} if a.vararg else set()) | ({a.kwarg.arg} if a.kwarg else set())) - decl
            self.freecache[("local", id(node))] = (local, decl)
        effects = {k: v for k, v in out.items() if k not in local and (k == _CWD or genv is None and (k in env or k in decl))
                   and env.get(k) is not v and env.get(k) != v}
        env.update(effects)
        self.memo[key] = (ret, effects, list(self.yields[ymark:]))
        return ret

    def module_file(self, path, env):
        """Namespace of the module at an absolute path: its
        top level runs; None if its text is not known (unknown code when an earlier step wrote it, see module)."""
        if path in self.modules:
            return self.modules[path]
        self.modules[path] = None
        got = self.files.get(path)
        text = got if isinstance(got, str) else self.resolve(path) if self.resolve is not None and got is None else None
        if not text:
            self.unknown_code([path], env)               # a file whose text is not known: unknown code (1, or 2 by its hint)
            return None
        try:
            tree = _ast.parse(text)
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            return None
        self.noprune = self.noprune or _mutates(tree)
        menv = self.block(tree.body, {_CWD: env.get(_CWD) or "/workspace", "__name__": _pp.splitext(_pp.basename(path))[0]})
        ns = {k: ("F", v[1], menv) if isinstance(v, tuple) and v[0] == "F" else v for k, v in menv.items() if k != _CWD}
        menv.update(ns)
        self.modules[path] = ns
        return ns

    def module(self, name, env):
        """Namespace of a module file the run wrote: its top-level code runs (its writes count), its functions keep the module as their globals."""
        import sys
        if self.resolve is None or not name or not _re.fullmatch(r"[A-Za-z_]\w*", name) or \
                name in getattr(sys, "stdlib_module_names", ()):
            return None
        if name in self.modules:
            return self.modules[name]
        self.modules[name] = None
        c = env.get(_CWD) or "/workspace"
        dirs = [c, "/workspace"] + [d for d in self.sys_path[::-1] if isinstance(d, str)]
        if self.argv and isinstance(self.argv[0], str) and "/" in self.argv[0] and not _wild(self.argv[0]):
            dirs.insert(0, _dirname(self.argv[0]))
        cands = [_norm((d if d.startswith("/") else c + "/" + d) + "/" + name + ".py") for d in dirs if not _wild(d)]
        text = next((t for t in (self.resolve(p) for p in cands) if t), None)
        if not text:
            hint = getattr(self.resolve, "hint", None)
            if hint is not None and any(hint(p) for p in cands):
                self.unknown_code(cands, env)            # a module the run wrote, its text not known
            return None
        try:
            tree = _ast.parse(text)
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            return None
        self.noprune = self.noprune or _mutates(tree)
        menv = self.block(tree.body, {_CWD: c, "__name__": name})
        ns = {k: ("F", v[1], menv) if isinstance(v, tuple) and v[0] == "F" else v for k, v in menv.items() if k != _CWD}
        menv.update(ns)
        self.modules[name] = ns
        return ns

    def argparse(self, oid, last, args, kw, env):
        """argparse: add_argument records an argument; parse_args binds them from sys.argv (positionals in order,
        --opt value / --opt=value, store_true flags); an argument the command line does not give takes its default."""
        specs = self.parsers.setdefault(oid, [])
        if last in ("add_argument_group", "add_mutually_exclusive_group"):
            return ("AP", oid)
        if last == "add_argument":
            names = [a for a in args if isinstance(a, str)]
            if not names:
                return _NP
            opt = names[0].startswith("-")
            dest = kw.get("dest") if isinstance(kw.get("dest"), str) else \
                (next((x for x in names if x.startswith("--")), names[0]).lstrip("-").replace("-", "_") if opt else names[0])
            act = kw.get("action") if isinstance(kw.get("action"), str) else "store"
            nargs = kw.get("nargs") if isinstance(kw.get("nargs"), str) else None
            specs.append((names, dest, opt, kw.get("default", _NP), act, nargs))
            return _NP
        if last in ("parse_args", "parse_known_args", "parse_intermixed_args"):
            argv = args[0] if args else kw.get("args")
            if isinstance(argv, tuple) and argv[0] == "T":
                toks = list(argv[1])
            elif (argv is None or argv == _NONE) and self.argv is not None:
                toks = list(self.argv[1:])
            else:
                toks = None
            ns = {}
            if toks is None or any(not isinstance(t, str) or _W in t for t in toks):
                ns = {sp[1]: _W for sp in specs}         # the command line is not known
            else:
                pos = [sp for sp in specs if not sp[2]]
                for sp in specs:
                    if sp[2]:
                        # a flag not given is False (store_true) / True (store_false)
                        ns[sp[1]] = _FALSE if sp[4] == "store_true" and sp[3] is _NP else \
                            _TRUE if sp[4] == "store_false" and sp[3] is _NP else \
                            _NP if sp[4] in ("store_true", "store_false", "count") else sp[3]
                i = 0
                while i < len(toks):
                    t = toks[i]
                    sp = next((x for x in specs if x[2] and (t in x[0] or t.split("=", 1)[0] in x[0])), None)
                    if sp is None and t.startswith("-") and t not in ("-", "--"):
                        ns = {x[1]: _W for x in specs}   # an abbreviated / unknown option: not modelled
                        pos = []
                        break
                    if sp is not None:
                        if sp[4] in ("store_true", "store_false", "count", "store_const", "help", "version"):
                            if sp[4] in ("store_true", "store_false"):
                                ns[sp[1]] = _TRUE if sp[4] == "store_true" else _FALSE
                            i += 1
                            continue
                        if "=" in t:
                            ns[sp[1]] = t.split("=", 1)[1]
                            i += 1
                            continue
                        ns[sp[1]] = toks[i + 1] if i + 1 < len(toks) else _IMP
                        i += 2
                        continue
                    if pos:
                        p0 = pos.pop(0)
                        if p0[5] in ("+", "*", "..."):
                            ns[p0[1]] = ("T", [x for x in toks[i:] if not x.startswith("-")])
                            break
                        ns[p0[1]] = t
                    i += 1
                for p0 in pos:
                    ns[p0[1]] = p0[3] if p0[5] in ("?", "*") else _IMP
            nsv = ("NS", ns)
            return ("T", [nsv, ("L", _W)]) if last == "parse_known_args" else nsv
        return _NP

    # -- statements
    def block(self, body, env):
        env = dict(env)
        for s in body:
            env = self.stmt(s, env)
        return env

    def stmt(self, s, env):
        T = _ast
        if isinstance(s, T.Assign):
            v = self.ev(s.value, env)                 # the right-hand side sees the bindings before the assignment
            for t in s.targets:
                self.bind(t, v, env)
        elif isinstance(s, T.AnnAssign):
            if s.value is not None:
                self.bind(s.target, self.ev(s.value, env), env)
        elif isinstance(s, T.AugAssign):
            cur = self.ev(_as_load(s.target), env)
            self.bind(s.target, self.binop(s.op, cur, self.ev(s.value, env)), env)
        elif isinstance(s, T.Expr):
            self.ev(s.value, env)
        elif isinstance(s, (T.For, T.AsyncFor)):
            it = self.ev(s.iter, env)
            inner = dict(env)
            self.bind(s.target, self.elem(it, env), inner)
            for _ in range(2):                         # loop-carried values
                inner = self.merge(inner, self.block(s.body, inner))
            env = self.merge(env, inner)
            env = self.merge(env, self.block(s.orelse, env))
        elif isinstance(s, T.While):
            if self.test(self.ev(s.test, env)) is False:   # while False:
                return self.block(s.orelse, env)
            inner = env
            for _ in range(2):
                inner = self.merge(inner, self.block(s.body, inner))
                self.ev(s.test, inner)
            env = self.merge(inner, self.block(s.orelse, inner))
        elif isinstance(s, T.If):
            t = self.test(self.ev(s.test, env))
            if t is not None:                          # a known test runs one branch
                return self.block(s.body if t else s.orelse, env)
            env = self.merge(self.block(s.body, env), self.block(s.orelse, env))
        elif isinstance(s, (T.With, T.AsyncWith)):
            inside = None
            for it in s.items:
                mark = len(self.yields)
                v = self.ev(it.context_expr, env)
                if len(self.yields) > mark:              # with cd(d): the body runs where the generator yielded
                    inside = self.yields[mark]
                    del self.yields[mark:]
                if isinstance(v, tuple) and v[0] == "CD":   # with contextlib.chdir(d)
                    inside = v[1] if v[1].startswith(("/", _W)) else _join([env.get(_CWD) or "/workspace", v[1]])
                if it.optional_vars is not None:
                    self.bind(it.optional_vars, v[1] if isinstance(v, tuple) and v[0] == "TD" else v, env)
            if inside is not None and inside != env.get(_CWD):
                after, env[_CWD] = env.get(_CWD), inside
                env = self.block(s.body, env)
                env[_CWD] = after
            else:
                env = self.block(s.body, env)
        elif isinstance(s, T.Try) or type(s).__name__ == "TryStar":
            b = self.block(s.body, env)
            out = b
            for h in s.handlers:
                if h.type is not None:
                    self.ev(h.type, env)
                he = self.merge(env, b)
                if h.name:
                    he[h.name] = _NP
                out = self.merge(out, self.block(h.body, he))
            out = self.merge(self.block(s.orelse, b), out)
            env = self.block(s.finalbody, out)
        elif isinstance(s, (T.FunctionDef, T.AsyncFunctionDef)):
            for d in s.decorator_list:
                self.ev(d, env)
            # default values are evaluated here, when the function is defined
            self.defaults[id(s)] = ([self.ev(d, env) for d in s.args.defaults],
                                    [self.ev(d, env) if d is not None else None for d in s.args.kw_defaults])
            if any(_deco_name(d) not in _PLAIN_DECOS for d in s.decorator_list):
                # a decorator of the code's own may call the function with other
                # arguments (k['inplace'] = True): its defaults are not known. Tradeoff: arguments the call passes are
                # still taken as given
                self.defaults[id(s)] = ([_W] * len(s.args.defaults), [_W if d is not None else None for d in s.args.kw_defaults])
            env[s.name] = ("F", s)
            self.funcs.append((s, None if not s.decorator_list else "escaped"))
        elif isinstance(s, T.ClassDef):
            for d in s.bases + s.decorator_list:
                self.ev(d, env)
            env[s.name] = ("C", s)
            cenv = dict(env)
            for x in s.body:
                if isinstance(x, (T.FunctionDef, T.AsyncFunctionDef)):
                    self.funcs.append((x, "method"))
                else:
                    cenv = self.stmt(x, cenv)
            self.clsattrs[id(s)] = {k: v for k, v in cenv.items() if k != _CWD and (k not in env or env[k] is not v)}
            if any(_deco_name(b) in ("Enum", "IntEnum", "StrEnum", "Flag", "IntFlag") for b in s.bases):
                # Enum members with literal values: Mode.COPY == Mode.INPLACE is known
                for x in s.body:
                    if isinstance(x, T.Assign) and len(x.targets) == 1 and isinstance(x.targets[0], T.Name) and \
                            isinstance(x.value, T.Constant) and not x.targets[0].id.startswith("_"):
                        nm = x.targets[0].id
                        self.clsattrs[id(s)][nm] = ("EN", s.name, repr(x.value.value), self.clsattrs[id(s)].get(nm, _NP))
        elif isinstance(s, T.Return):
            v = self.ev(s.value, env) if s.value is not None else _NP
            if self.returns:
                self.returns[-1].append(v)
        elif isinstance(s, T.Delete):
            for t in s.targets:
                if isinstance(t, T.Name):
                    env.pop(t.id, None)
                elif isinstance(t, T.Subscript) and isinstance(t.value, T.Name) and isinstance(env.get(t.value.id), tuple) \
                        and env[t.value.id][0] in ("L", "T"):
                    # del files[0]: a literal list loses that element, else no known order
                    cur, i = env[t.value.id], self.const_int(t.slice)
                    env[t.value.id] = ("T", cur[1][:i] + cur[1][i + 1:]) if cur[0] == "T" and i is not None and \
                        -len(cur[1]) <= i < len(cur[1]) and i != -1 else ("T", cur[1][:-1]) if cur[0] == "T" and i == -1 \
                        else ("L", self.elem(cur, env))
                else:
                    self.ev(t, env)
        elif isinstance(s, T.Import):
            for a in s.names:
                ns = self.module(a.name, env) if "." not in a.name else None
                if ns is not None:
                    env[a.asname or a.name] = ("NSM", ns)
                else:
                    env[a.asname or a.name.split(".")[0]] = ("M", a.name if a.asname else a.name.split(".")[0])
        elif isinstance(s, T.ImportFrom):
            ns = self.module(s.module, env) if s.module and "." not in s.module and not s.level else None
            for a in s.names:
                if ns is not None:
                    if a.name == "*":
                        env.update({k: v for k, v in ns.items() if not k.startswith("_")})
                    else:
                        env[a.asname or a.name] = ns.get(a.name, _W)
                elif a.name == "*":
                    self.star = True
                else:
                    env[a.asname or a.name] = ("M", (s.module or "_local") + "." + a.name)
        elif hasattr(T, "Match") and isinstance(s, T.Match):
            self.ev(s.subject, env)
            out = env
            for c in s.cases:
                ce = dict(env)
                for x in _ast.walk(c.pattern):
                    nm = getattr(x, "name", None) or getattr(x, "rest", None)
                    if isinstance(nm, str):
                        ce[nm] = _W
                out = self.merge(out, self.block(c.body, ce))
            env = out
        else:                                          # Raise, Assert, Global, Pass, Break, Continue ...
            for c in T.iter_child_nodes(s):
                if isinstance(c, T.expr):
                    self.ev(c, env)
        return env

    def run(self, tree):
        self.noprune = self.noprune or _mutates(tree)
        env = self.block(tree.body, self.env0)
        # functions that were not called with known arguments but may run (callbacks, decorated functions, methods of a
        # class the code uses, lambdas): their parameters are not known
        nodes = list(_ast.walk(tree))
        callee = {id(x.func) for x in nodes if isinstance(x, _ast.Call)}
        refs = {x.id for x in nodes if isinstance(x, _ast.Name) and isinstance(x.ctx, _ast.Load)}
        values = {x.id for x in nodes if isinstance(x, _ast.Name) and isinstance(x.ctx, _ast.Load) and id(x) not in callee}
        classes = {id(f): c.name for c in nodes if isinstance(c, _ast.ClassDef) for f in c.body}
        i = 0
        while i < len(self.funcs):
            fn, how = self.funcs[i]
            i += 1
            if id(fn) in self.called:
                continue
            if how == "method":
                used = classes.get(id(fn)) in refs
            elif isinstance(fn, _ast.Lambda):
                used = True
            else:
                used = how == "escaped" or fn.name in values
            if used:
                a = fn.args
                self.invoke(fn, [_W] * len(a.posonlyargs + a.args), {p.arg: _W for p in a.kwonlyargs}, env)
        # a write through an unknown part in code that lists files (glob, listdir,
        # walk, an archive's members) may hit any listed file: it counts like naming the file
        return 2 if self.level == 1 and self.lists else self.level


def _json_value(o, depth=0):
    """A JSON value as a _PyScan value."""
    if isinstance(o, str):
        return o
    if o is True or o is False:
        return _TRUE if o else _FALSE
    if o is None:
        return _NONE
    if isinstance(o, (int, float)):
        return _NUM
    if depth > 6:
        return _NP
    if isinstance(o, list):
        return ("T", [_json_value(x, depth + 1) for x in o[:200]]) if len(o) <= 200 else ("L", _W)
    if isinstance(o, dict):
        return ("D", {k: _json_value(v, depth + 1) for k, v in list(o.items())[:200] if isinstance(k, str)})
    return _NP


def _py_scan(code, base, rel=None, cwd="/workspace", members=None, argv=None, environ=None, resolve=None, nolink=False):
    """Level (_path_level) of the writes of Python code for the file `base`, or None if the code does not parse / is too
    large to walk. argv: sys.argv as the command gave it (None: unknown); environ: ((name, alternatives), ...) the shell
    set; resolve(path) -> text of a file earlier steps wrote (scripts the code runs). nolink: links the code makes are not writes. Not cached when resolve is given."""
    env = tuple(sorted(dict(environ or ()).items()))
    uses = resolve is not None
    key = (code, base, rel, cwd, argv, env, nolink)
    if members is None and not uses and key in _SCAN_CACHE:
        return _SCAN_CACHE[key]
    try:
        tree = _ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        r = None
    else:
        sc = _PyScan(base, rel, cwd, members, argv, env, resolve)
        sc.nolink = nolink
        try:
            r = sc.run(tree)
        except _Found:
            r = 2
        except (_Stop, RecursionError):
            r = None
        except Exception:  # noqa: BLE001 - an analysis error must not pass a write: fall back to the patterns
            r = None
    if members is None and not uses:
        if len(_SCAN_CACHE) > 4000:
            _SCAN_CACHE.clear()
        _SCAN_CACHE[key] = r
    return r


_PY_FILES = {}


def _py_files(code, cwd="/workspace", resolve=None):
    """{absolute path: text} of the files Python code writes with a known text.
    resolve(path) gives the texts earlier steps wrote (src = open(p).read();
    open(p, "w").write(src.replace(a, b)) is known exactly; not cached then); a text with unknown parts is not known."""
    key = (code, cwd)
    if resolve is not None or key not in _PY_FILES:
        out = {}
        try:
            sc = _PyScan("\0none\0", None, cwd, argv=_PYTOOL_ARGV, resolve=resolve)
            sc.run(_ast.parse(code))
            out = {k: v for k, v in sc.files.items() if isinstance(v, str) and not _wild(k) and not _wild(v)}
        except Exception:  # noqa: BLE001
            pass
        if resolve is not None:
            return out
        if len(_PY_FILES) > 2000:
            _PY_FILES.clear()
        _PY_FILES[key] = out
    return _PY_FILES[key]


def _py_rewrites(code, base, rel=None, cwd="/workspace"):
    """Python code: True if it may write / replace / remove the file named `base`. A path value is
    followed through variables, Path() / os.path.join / "/" / string concatenation and f-strings, and through loops over
    glob() patterns that match the name or over directory listings; values derived otherwise (img = cv2.imread(p),
    p.stem + ".txt", name.replace(".jpg", ""), p.with_suffix(".json")) are other files. Targets: p.write_bytes / write_text
    / unlink, open(p, "w..."), Path(p).open("wb"), x.save(p) / imwrite(p, ..), shutil.copy(src, p), os.replace / rename /
    shutil.move with p on either side, Path.rename / replace(p), subprocess / os.system shell text that writes the name.
    every expression is reduced to the shape of the path it builds, statements are followed in order
    (a re-bound variable no longer names the file; branches and loop bodies add), tuple assignments / loops over pairs bind
    element by element, dict entries and PIL's im.filename are followed, listing variables count as listings; the shape
    names the file only as a whole name in the material's directory ("crop_map.png", "backup/map.png", "map.png.json" are
    other files).
    the right-hand side of an assignment is read before the target is re-bound
    (p = Path(p), p = str(p), p = p.resolve() keep the file); relative paths start at the step's working directory (args
    workdir, os.chdir); a function defined in the code is followed into its body with its parameters bound to the call's
    arguments (callbacks / methods with unknown arguments); shutil.copy / move into a directory write dir/<name>;
    extractall / unpack_archive write their members; os.open with read-only flags is a read. Only the destination argument
    of a write counts, and a destination whose value is not known (an unbound name, an unknown argument) is a possible
    write of the file (level 1), never silently another file.
    sys.argv as the command gave it (the python tool: no arguments), environment
    variables the shell set (others take os.environ.get's default), argparse, namedtuple / dataclass fields, format_map,
    string.Template, relpath / relative_to, itertools, dict.update, `global` / nonlocal / os.chdir inside functions,
    a JSON file the code wrote itself, modules and scripts earlier steps wrote; an unmodelled call's result or a module
    attribute used as a destination is an unknown path; path methods (with_suffix, with_name, replace ...) keep what is
    known of a path with unknown parts; a write through an unknown part in code that lists files counts as naming it.
    None if the code does not parse."""
    r = _py_scan(code, base, rel, cwd)
    return None if r is None else r > 0


# -- shell: parsed and walked in execution order ---------------------------------
# Shell text is split into words (quotes, $(...), `...`, ${...}, heredocs) and parsed (lists, && / ||, pipelines, ( ),
# { }, if / for / while / until / case, functions). The walk keeps a state of ALTERNATIVES: after a branch, a loop body,
# a conditional command (`a && cd x`, `[ .. ] || T=..`) the variables and the working directory are the union of what
# each path leaves; a subshell, a pipeline element or a command substitution leaves the caller's state alone. Each
# simple command is recorded with its expanded words (an unknown part is the wildcard _W) and the directories it may run
# in; Python run inline (-c, heredocs, scripts, `python3 - args <<EOF`) is recorded with the text the shell gives it
# (variables and loop items substituted into "..." and unquoted heredocs) and its sys.argv. bash -c / eval / source /
# shell functions / xargs / find -exec are followed; scripts written earlier in the command (cat > f <<EOF, printf /
# echo > f) or by earlier steps (resolve) are read.

_SH_RESERVED = frozenset(("if", "then", "elif", "else", "fi", "for", "select", "in", "do", "done", "while", "until",
                          "case", "esac", "function", "{", "}", "!", "[[", "]]", "time"))
_SH_STOP = frozenset(" \t\r\n;&|()<>")
_SH_REDIR = _re.compile(r"(\d*)(&>>|&>|<<<|<<-|<<|<>|<&|>>|>&|>\||<|>)")
_SH_OPRE = _re.compile(r"&&|\|\||;;&|;;|;&|\|&|[;&|()\n]")
_SH_NAME = _re.compile(r"[A-Za-z_]\w*")
_SH_ASSIGN_W = _re.compile(r"([A-Za-z_]\w*)(\+?)=")
_HOME = "/root"
_SH_CAP = 8              # alternatives kept per word / variable before they collapse to the wildcard


class _ShErr(Exception):
    pass


def _sh_skip_sq(s, i):
    j = s.find("'", i)
    return len(s) if j < 0 else j + 1


def _sh_scan_dq(s, i):
    """Index after the closing double quote (s[i - 1] opened it)."""
    n = len(s)
    while i < n:
        c = s[i]
        if c == "\\":
            i += 2
        elif c == '"':
            return i + 1
        elif c == "$" and s[i + 1:i + 2] == "(":
            i = _sh_scan_paren(s, i + 2)
        elif c == "$" and s[i + 1:i + 2] == "{":
            i = _sh_scan_brace(s, i + 2)
        elif c == "`":
            i = _sh_scan_bt(s, i + 1)
        else:
            i += 1
    return n


def _sh_scan_bt(s, i):
    n = len(s)
    while i < n:
        if s[i] == "\\":
            i += 2
        elif s[i] == "`":
            return i + 1
        else:
            i += 1
    return n


def _sh_scan_paren(s, i):
    """Index after the ')' that closes the '(' at s[i - 1] (quotes, nested $( ), `...` and comments skipped)."""
    depth, n = 1, len(s)
    while i < n:
        c = s[i]
        if c == "\\":
            i += 2
            continue
        if c == "'":
            i = _sh_skip_sq(s, i + 1)
            continue
        if c == '"':
            i = _sh_scan_dq(s, i + 1)
            continue
        if c == "`":
            i = _sh_scan_bt(s, i + 1)
            continue
        if c == "#" and (i == 0 or s[i - 1] in " \t\n;|&("):
            j = s.find("\n", i)
            i = n if j < 0 else j
            continue
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return n


def _sh_scan_brace(s, i):
    """Index after the '}' that closes '${' (s[i - 2:i])."""
    n = len(s)
    while i < n:
        c = s[i]
        if c == "\\":
            i += 2
        elif c == "'":
            i = _sh_skip_sq(s, i + 1)
        elif c == '"':
            i = _sh_scan_dq(s, i + 1)
        elif c == "$" and s[i + 1:i + 2] == "{":
            i = _sh_scan_brace(s, i + 2)
        elif c == "$" and s[i + 1:i + 2] == "(":
            i = _sh_scan_paren(s, i + 2)
        elif c == "`":
            i = _sh_scan_bt(s, i + 1)
        elif c == "}":
            return i + 1
        else:
            i += 1
    return n


def _sh_unbt(t):
    """Text of a `...` command substitution (\\` \\$ \\\\ unescaped)."""
    return _re.sub(r"\\([`$\\])", r"\1", t)


def _sh_param(content, dq, base):
    """${...} -> ("var", name, op, arg_parts, dq)."""
    m = _re.match(r"(#?)([A-Za-z_]\w*|\d+|[@*#?$!\-])(\[[^\]]*\])?", content)
    if not m or content.startswith("!"):
        return ("var", "", "unk", None, dq)
    name, rest = m.group(2), content[m.end():]
    if m.group(3):
        return ("var", name, "unk", None, dq)
    if m.group(1):
        return ("var", name, "len", None, dq) if not rest else ("var", "", "unk", None, dq)
    if not rest:
        return ("var", name, "", None, dq)
    for op in (":-", ":=", ":+", ":?", "-", "=", "+", "?", "%%", "%", "##", "#", "//", "/#", "/%", "/", "^^", "^", ",,", ","):
        if rest.startswith(op):
            arg = rest[len(op):]
            parts = _sh_word(arg, 0, base, until=None, dq=dq)[0] if arg else []
            return ("var", name, op, parts, dq)
    if rest.startswith(":"):
        return ("var", name, "sub", rest[1:], dq)
    return ("var", name, "unk", None, dq)


def _sh_dollar(s, i, dq, base):
    """The expansion starting at s[i] == '$': (part, end) or (None, i + 1) for a literal '$'."""
    nx = s[i + 1:i + 2]
    if s.startswith("$((", i):
        j = _sh_scan_paren(s, i + 2)
        return ("arith", s[i + 3:j - 2], dq), j
    if nx == "(":
        j = _sh_scan_paren(s, i + 2)
        return ("cmd", s[i + 2:j - 1], dq, base + i + 2), j
    if nx == "{":
        j = _sh_scan_brace(s, i + 2)
        return _sh_param(s[i + 2:j - 1], dq, base + i + 2), j
    m = _SH_NAME.match(s, i + 1)
    if m:
        return ("var", m.group(0), "", None, dq), m.end()
    if nx and (nx.isdigit() or nx in "@*#?$!-"):
        return ("var", nx, "", None, dq), i + 2
    return None, i + 1


def _sh_dq_parts(s, a, b, base):
    """Parts of the text s[a:b] inside double quotes."""
    parts, buf, i = [], [], a
    while i < b:
        c = s[i]
        if c == "\\" and i + 1 < b:
            if s[i + 1] in '$`"\\':
                buf.append(s[i + 1])
            elif s[i + 1] != "\n":
                buf.append(s[i:i + 2])
            i += 2
            continue
        if c == "$":
            p, j = _sh_dollar(s, i, True, base)
            if p is not None:
                if buf:
                    parts.append(("lit", "".join(buf), True))
                    buf = []
                parts.append(p)
                i = j
                continue
        if c == "`":
            j = _sh_scan_bt(s, i + 1)
            if buf:
                parts.append(("lit", "".join(buf), True))
                buf = []
            parts.append(("cmd", _sh_unbt(s[i + 1:j - 1]), True, base + i + 1))
            i = j
            continue
        buf.append(c)
        i += 1
    if buf:
        parts.append(("lit", "".join(buf), True))
    if not parts:
        parts.append(("lit", "", True))
    return parts


def _sh_heredoc_parts(body, base):
    """Parts of an unquoted heredoc body: expansions, backslash before $ ` \\ newline; quotes are literal."""
    parts, buf, i, n = [], [], 0, len(body)
    while i < n:
        c = body[i]
        if c == "\\" and i + 1 < n and body[i + 1] in "$`\\\n":
            if body[i + 1] != "\n":
                buf.append(body[i + 1])
            i += 2
            continue
        if c == "$":
            p, j = _sh_dollar(body, i, True, base)
            if p is not None:
                if buf:
                    parts.append(("lit", "".join(buf), True))
                    buf = []
                parts.append(p)
                i = j
                continue
        if c == "`":
            j = _sh_scan_bt(body, i + 1)
            if buf:
                parts.append(("lit", "".join(buf), True))
                buf = []
            parts.append(("cmd", _sh_unbt(body[i + 1:j - 1]), True, base + i + 1))
            i = j
            continue
        buf.append(c)
        i += 1
    if buf:
        parts.append(("lit", "".join(buf), True))
    return parts


def _sh_word(s, i, base=0, until=_SH_STOP, dq=False):
    """Parts of the word starting at s[i] and its end. until=None: read to the end of s (a ${x:-word} argument)."""
    parts, buf, n = [], [], len(s)

    def flush():
        if buf:
            parts.append(("lit", "".join(buf), dq))
            buf.clear()
    while i < n:
        c = s[i]
        if until is not None and c in until:
            if c == "(" and buf and (buf[-1] == "=" or buf[-1] in "@!?*+"):   # a=(x y) arrays, extglob
                j = _sh_scan_paren(s, i + 1)
                buf.append(s[i:j])
                i = j
                continue
            break
        if c == "\\":
            if s[i + 1:i + 2] == "\n":
                i += 2
                continue
            flush()
            parts.append(("lit", s[i + 1:i + 2], True))
            i += 2
            continue
        if c == "'" and not dq:
            j = _sh_skip_sq(s, i + 1)
            flush()
            parts.append(("lit", s[i + 1:j - 1], True))
            i = j
            continue
        if c == "$" and s[i + 1:i + 2] == "'" and not dq:                # $'...' (ANSI-C)
            j, out = i + 2, []
            while j < n and s[j] != "'":
                if s[j] == "\\" and j + 1 < n:
                    e = s[j + 1]
                    out.append({"n": "\n", "t": "\t", "r": "\r", "\\": "\\", "'": "'", '"': '"', "a": "\a", "e": "\x1b",
                                "0": ""}.get(e, "\\" + e))
                    j += 2
                else:
                    out.append(s[j])
                    j += 1
            flush()
            parts.append(("lit", "".join(out), True))
            i = j + 1
            continue
        if c == '"' and not dq or c == "$" and s[i + 1:i + 2] == '"' and not dq:
            st = i + (2 if c == "$" else 1)
            j = _sh_scan_dq(s, st)
            flush()
            parts.extend(_sh_dq_parts(s, st, j - 1, base))
            i = j
            continue
        if c == "$":
            p, j = _sh_dollar(s, i, dq, base)
            if p is not None:
                flush()
                parts.append(p)
                i = j
                continue
        if c == "`":
            j = _sh_scan_bt(s, i + 1)
            flush()
            parts.append(("cmd", _sh_unbt(s[i + 1:j - 1]), dq, base + i + 1))
            i = j
            continue
        buf.append(c)
        i += 1
    flush()
    return parts, i


def _sh_lex(s):
    """Tokens: ["w", parts, start, end] / ["op", op, start, end] / ["redir", op, fd, start, end, heredoc info] /
    ["arith", text, start, end]."""
    toks, pend, i, n = [], [], 0, len(s)
    while i < n:
        c = s[i]
        if c in " \t\r":
            i += 1
            continue
        if c == "\\" and s[i + 1:i + 2] == "\n":
            i += 2
            continue
        if c == "#":
            j = s.find("\n", i)
            i = n if j < 0 else j
            continue
        if c == "\n":
            toks.append(["op", "\n", i, i + 1])
            i += 1
            for info in pend:                          # heredoc bodies start after the line that opened them
                lines, j, done = [], i, False
                while j < n:
                    k = s.find("\n", j)
                    k = n if k < 0 else k
                    line = s[j:k]
                    if line.strip() == info["delim"]:
                        j, done = k + 1, True
                        break
                    lines.append(line.lstrip("\t") if info["strip"] else line)
                    j = k + 1
                info["body"], info["pos"] = "\n".join(lines) + ("\n" if lines else ""), i
                info["end"] = j if done else n
                i = j if done else n
            pend = []
            continue
        if c in "<>" and s[i + 1:i + 2] == "(":           # process substitution <(cmd) / >(cmd): a /dev/fd path
            j = _sh_scan_paren(s, i + 2)
            parts, k = _sh_word(s, j)
            toks.append(["w", [("proc", s[i + 2:j - 1], False, i + 2)] + parts, i, k])
            i = k
            continue
        m = _SH_REDIR.match(s, i)
        if m:
            op = m.group(2)
            tok = ["redir", op, m.group(1), i, m.end(), None]
            toks.append(tok)
            i = m.end()
            if op in ("<<", "<<-"):
                while i < n and s[i] in " \t":
                    i += 1
                parts, j = _sh_word(s, i)
                delim = "".join(p[1] for p in parts if p[0] == "lit") or s[i:j]
                tok[5] = {"delim": delim.strip(), "quoted": any(p[2] for p in parts if p[0] == "lit") or not parts,
                          "strip": op == "<<-", "body": None, "pos": j, "end": j}
                tok[4] = j
                pend.append(tok[5])
                i = j
            continue
        if s.startswith("((", i) and (not toks or toks[-1][0] in ("op", "redir") or toks[-1][0] == "w" and
                                      toks[-1][1] == [("lit", "for", False)]):
            j = _sh_scan_paren(s, i + 1)
            toks.append(["arith", s[i + 2:j - 2], i, j])
            i = j
            continue
        m = _SH_OPRE.match(s, i)
        if m:
            toks.append(["op", m.group(0), i, m.end()])
            i = m.end()
            continue
        parts, j = _sh_word(s, i)
        if j <= i:
            i += 1
            continue
        toks.append(["w", parts, i, j])
        i = j
    for info in pend:                                   # a heredoc opened on the last line has no body
        info["body"] = ""
    return toks


def _sh_lit(tok):
    """The plain text of a word token made only of unquoted literal text (a reserved word candidate), else None."""
    if tok is not None and tok[0] == "w" and len(tok[1]) == 1 and tok[1][0][0] == "lit" and not tok[1][0][2]:
        return tok[1][0][1]
    return None


class _ShParse:
    """Recursive descent over _sh_lex tokens. Nodes: ("list", [andor]), ("andor", pipe, [(op, pipe)]),
    ("pipe", [cmd], negated), ("simple", assigns, words, redirs, start, end), ("sub" | "group", list, redirs, start),
    ("if", [(cond, body)], else, redirs, start), ("for", name, items | None, body, redirs, start),
    ("while", cond, body, until, redirs, start), ("case", word, [(patterns, body, ";;" | ";&" | ";;&")], redirs, start),
    ("func", name, body, start), ("arith", text, redirs, start)."""

    def __init__(self, toks):
        self.t, self.i = toks, 0

    def peek(self, k=0):
        return self.t[self.i + k] if self.i + k < len(self.t) else None

    def isop(self, tok, *ops):
        return tok is not None and tok[0] == "op" and tok[1] in ops

    def skip_nl(self):
        while self.isop(self.peek(), "\n"):
            self.i += 1

    def expect_word(self, w):
        if _sh_lit(self.peek()) != w:
            raise _ShErr(w)
        self.i += 1

    def expect_op(self, op):
        if not self.isop(self.peek(), op):
            raise _ShErr(op)
        self.i += 1

    def parse_list(self, stops=()):
        items = []
        while True:
            while self.isop(self.peek(), "\n", ";", "&"):
                self.i += 1
            tok = self.peek()
            if tok is None or tok[0] == "op" and tok[1] in stops or _sh_lit(tok) in stops:
                break
            items.append(self.parse_andor())
            tok = self.peek()
            if self.isop(tok, ";", "&", "\n"):
                self.i += 1
                continue
            if tok is None or tok[0] == "op" and tok[1] in stops or _sh_lit(tok) in stops:
                break
            raise _ShErr(tok[1] if tok else None)
        return ("list", items)

    def parse_andor(self):
        first, rest = self.parse_pipe(), []
        while self.isop(self.peek(), "&&", "||"):
            op = self.peek()[1]
            self.i += 1
            self.skip_nl()
            rest.append((op, self.parse_pipe()))
        return ("andor", first, rest)

    def parse_pipe(self):
        neg = False
        while _sh_lit(self.peek()) in ("!", "time"):
            neg = neg != (_sh_lit(self.peek()) == "!")
            self.i += 1
            if _sh_lit(self.peek()) == "-p":
                self.i += 1
        cmds = [self.parse_command()]
        while self.isop(self.peek(), "|", "|&"):
            self.i += 1
            self.skip_nl()
            cmds.append(self.parse_command())
        return ("pipe", cmds, neg)        # neg: `! cmd`

    def redirs(self):
        out = []
        while self.peek() is not None and self.peek()[0] == "redir":
            out.append(self.redir())
        return out

    def redir(self):
        tok = self.peek()
        self.i += 1
        if tok[1] in ("<<", "<<-"):
            return (tok[1], tok[2], None, tok[5])
        tgt = self.peek()
        if tgt is not None and tgt[0] == "w":
            self.i += 1
            return (tok[1], tok[2], tgt[1], None)
        return (tok[1], tok[2], None, None)

    def parse_command(self):
        tok = self.peek()
        if tok is None:
            raise _ShErr("eof")
        if self.isop(tok, "("):
            self.i += 1
            body = self.parse_list(stops=(")",))
            self.expect_op(")")
            return ("sub", body, self.redirs(), tok[2])
        if tok[0] == "arith":
            self.i += 1
            return ("arith", tok[1], self.redirs(), tok[2])
        w = _sh_lit(tok)
        if w == "{":
            self.i += 1
            body = self.parse_list(stops=("}",))
            self.expect_word("}")
            return ("group", body, self.redirs(), tok[2])
        if w == "if":
            self.i += 1
            clauses = []
            cond = self.parse_list(stops=("then",))
            self.expect_word("then")
            clauses.append((cond, self.parse_list(stops=("elif", "else", "fi"))))
            while _sh_lit(self.peek()) == "elif":
                self.i += 1
                cond = self.parse_list(stops=("then",))
                self.expect_word("then")
                clauses.append((cond, self.parse_list(stops=("elif", "else", "fi"))))
            els = None
            if _sh_lit(self.peek()) == "else":
                self.i += 1
                els = self.parse_list(stops=("fi",))
            self.expect_word("fi")
            return ("if", clauses, els, self.redirs(), tok[2])
        if w in ("for", "select"):
            self.i += 1
            if self.peek() is not None and self.peek()[0] == "arith":
                self.i += 1
                while self.isop(self.peek(), ";", "\n"):
                    self.i += 1
                self.expect_word("do")
                body = self.parse_list(stops=("done",))
                self.expect_word("done")
                return ("while", ("list", []), body, False, self.redirs(), tok[2])
            name = _sh_lit(self.peek())
            if name is None:
                raise _ShErr("for")
            self.i += 1
            self.skip_nl()
            items = None
            if _sh_lit(self.peek()) == "in":
                self.i += 1
                items = []
                while self.peek() is not None and self.peek()[0] == "w":
                    items.append(self.peek())
                    self.i += 1
            while self.isop(self.peek(), ";", "\n"):
                self.i += 1
            self.expect_word("do")
            body = self.parse_list(stops=("done",))
            self.expect_word("done")
            return ("for", name, items, body, self.redirs(), tok[2])
        if w in ("while", "until"):
            self.i += 1
            cond = self.parse_list(stops=("do",))
            self.expect_word("do")
            body = self.parse_list(stops=("done",))
            self.expect_word("done")
            return ("while", cond, body, w == "until", self.redirs(), tok[2])
        if w == "case":
            self.i += 1
            subj = self.peek()
            self.i += 1
            self.skip_nl()
            self.expect_word("in")
            arms = []
            while True:
                while self.isop(self.peek(), "\n", ";"):
                    self.i += 1
                if _sh_lit(self.peek()) == "esac":
                    self.i += 1
                    break
                if self.peek() is None:
                    raise _ShErr("case")
                if self.isop(self.peek(), "("):
                    self.i += 1
                pats = []
                while self.peek() is not None and self.peek()[0] == "w":
                    pats.append(self.peek())
                    self.i += 1
                    if self.isop(self.peek(), "|"):
                        self.i += 1
                self.expect_op(")")
                body = self.parse_list(stops=(";;", ";&", ";;&", "esac"))
                term = ";;"
                if self.isop(self.peek(), ";;", ";&", ";;&"):
                    term = self.peek()[1]
                    self.i += 1
                arms.append((pats, body, term))
            return ("case", subj, arms, self.redirs(), tok[2])
        if w == "function":
            self.i += 1
            name = _sh_lit(self.peek())
            self.i += 1
            if self.isop(self.peek(), "(") and self.isop(self.peek(1), ")"):
                self.i += 2
            self.skip_nl()
            return ("func", name, self.parse_command(), tok[2])
        if w == "[[":
            words, start = [], tok[2]
            while self.peek() is not None and _sh_lit(self.peek()) != "]]":
                t = self.peek()
                if t[0] == "w":
                    words.append(t)
                self.i += 1
            end = self.peek()[3] if self.peek() is not None else start
            self.i += 1
            return ("simple", [], [tok] + words, [], start, end)
        if tok[0] == "w" and w is not None and self.isop(self.peek(1), "(") and self.isop(self.peek(2), ")"):
            self.i += 3
            self.skip_nl()
            return ("func", w, self.parse_command(), tok[2])
        return self.parse_simple()

    def parse_simple(self):
        assigns, words, redirs = [], [], []
        start = end = self.peek()[2]
        while True:
            tok = self.peek()
            if tok is None:
                break
            if tok[0] == "redir":
                redirs.append(self.redir())
                end = max(end, tok[4])
                continue
            if tok[0] != "w":
                break
            if not words and tok[1] and tok[1][0][0] == "lit" and not tok[1][0][2] and _SH_ASSIGN_W.match(tok[1][0][1]):
                assigns.append(tok)
            else:
                words.append(tok)
            end = tok[3]
            self.i += 1
        if not (assigns or words or redirs):
            raise _ShErr(self.peek()[1] if self.peek() else None)
        return ("simple", assigns, words, redirs, start, end)

    def flat(self):
        """Fallback when the text does not parse: every command runs unconditionally, reserved words are dropped."""
        items, cur, redirs = [], [], []
        for tok in self.t + [["op", "\n", 0, 0]]:
            if tok[0] == "op":
                if cur or redirs:
                    items.append(("andor", ("pipe", [("simple", [], cur, redirs, cur[0][2] if cur else 0,
                                                      cur[-1][3] if cur else 0)]), []))
                cur, redirs = [], []
            elif tok[0] == "redir":
                redirs.append((tok[1], tok[2], None, tok[5]))
            elif tok[0] == "w" and not (not cur and _sh_lit(tok) in _SH_RESERVED):
                if redirs and redirs[-1][2] is None and redirs[-1][3] is None:
                    redirs[-1] = (redirs[-1][0], redirs[-1][1], tok[1], None)
                else:
                    cur.append(tok)
        return ("list", items)


def _sh_parse(text):
    """(tree, complete): the parse of shell text; complete=False when it fell back to the flat reading."""
    toks = _sh_lex(text)
    p = _ShParse(toks)
    try:
        tree = p.parse_list()
        if p.i < len(toks):
            raise _ShErr("trailing")
        return tree, True
    except (_ShErr, IndexError, TypeError):
        return _ShParse(toks).flat(), False


def _sh_cap(vals, cap=_SH_CAP):
    """Alternatives without repeats; too many collapse to one shape with the parts they share."""
    out = []
    for v in vals:
        if v not in out:
            out.append(v)
    if len(out) <= cap:
        return tuple(out)
    strs = [v for v in out if isinstance(v, str)]
    pre = _pp.commonprefix(strs) if strs else ""
    suf = _pp.commonprefix([v[len(pre):][::-1] for v in strs])[::-1] if strs else ""
    return (pre + _W + suf,)


def _sh_single(alts):
    return alts[0] if len(alts) == 1 and isinstance(alts[0], str) else None


def _sh_brace(text):
    """Brace expansion of unquoted literal text: {a,b} / {1..3} -> [words] (None if there is none)."""
    m = next((x for x in _re.finditer(r"\{([^{}]*)\}", text) if "," in x.group(1)
              or _re.fullmatch(r"-?\d+\.\.-?\d+|[A-Za-z]\.\.[A-Za-z]", x.group(1))), None)
    if not m:
        return None
    inner = m.group(1)
    r = _re.fullmatch(r"(-?\d+)\.\.(-?\d+)", inner)
    if r:
        a, b = int(r.group(1)), int(r.group(2))
        if abs(b - a) > 64:
            return None
        items = [str(x) for x in (range(a, b + 1) if a <= b else range(a, b - 1, -1))]
    elif _re.fullmatch(r"[A-Za-z]\.\.[A-Za-z]", inner):
        a, b = ord(inner[0]), ord(inner[-1])
        items = [chr(x) for x in (range(a, b + 1) if a <= b else range(a, b - 1, -1))]
    else:
        items = inner.split(",")
    out = []
    for it in items[:32]:
        w = text[:m.start()] + it + text[m.end():]
        out.extend(_sh_brace(w) or [w])
    return out[:32]


def _sh_trim(v, pat, op):
    """${v%pat} ${v%%pat} ${v#pat} ${v##pat} on a shape."""
    if v is None:
        return _W
    if pat is None:
        return _W
    if not any(c in pat for c in "*?["):
        if op in ("%", "%%"):
            return v[:-len(pat)] if pat and v.endswith(pat) else v
        return v[len(pat):] if pat and v.startswith(pat) else v
    if not _wild(v):
        import fnmatch
        rng = range(len(v) + 1)
        if op in ("%", "%%"):
            cuts = [i for i in (reversed(rng) if op == "%" else rng) if fnmatch.fnmatchcase(v[i:], pat)]
            return v[:cuts[0]] if cuts else v
        cuts = [i for i in (rng if op == "#" else reversed(rng)) if fnmatch.fnmatchcase(v[:i], pat)]
        return v[cuts[0]:] if cuts else v
    if op == "##" and pat == "*/":
        return _basename(v)
    if op == "%" and pat == "/*":
        return _dirname(v) or v
    if op == "%" and pat == ".*":
        return _splitext(v)[0]
    if op == "#" and pat == "*.":
        return _W
    return _W


class _ShStop(Exception):
    pass


class _ShState:
    __slots__ = ("vars", "exported", "cwd", "old", "stack", "funcs", "args", "dead", "stdin")

    def __init__(self, cwd):
        self.vars, self.exported, self.cwd, self.old, self.stack = {}, frozenset(), (cwd,), (_W,), ()
        self.funcs, self.args, self.dead, self.stdin = {}, None, False, None

    def copy(self):
        n = _ShState.__new__(_ShState)
        n.vars, n.exported, n.cwd, n.old, n.stack = dict(self.vars), self.exported, self.cwd, self.old, self.stack
        n.funcs, n.args, n.dead, n.stdin = dict(self.funcs), self.args, self.dead, self.stdin
        return n


def _sh_merge(states):
    """The state after one of several paths ran (the union of their alternatives); dead paths (exit) do not count."""
    live = [s for s in states if not s.dead]
    if not live:
        return states[-1]
    if len(live) == 1:
        return live[0]
    r = live[0].copy()
    for k in set().union(*(s.vars for s in live)):
        r.vars[k] = _sh_cap([v for s in live for v in s.vars.get(k, (None,))])
    r.exported = frozenset().union(*(s.exported for s in live))
    r.cwd = _sh_cap([c for s in live for c in s.cwd], 4)
    r.cwd = r.cwd if len(r.cwd) <= 4 and not any(_W in c and c != r.cwd[0] for c in r.cwd[1:]) else r.cwd
    r.old = _sh_cap([c for s in live for c in s.old], 4)
    r.stack = r.stack if all(s.stack == r.stack for s in live) else None
    for s in live[1:]:
        r.funcs.update(s.funcs)
    r.args = r.args if all(s.args == r.args for s in live) else None
    r.stdin = r.stdin if all(s.stdin == r.stdin for s in live) else None
    return r


def _sh_loop_vars(node, depth=0):
    """Names the for loops inside a parse node bind (each binds it again before its body reads it)."""
    out = set()
    if depth > 40 or not isinstance(node, (tuple, list)):
        return out
    if node and node[0] == "for" and isinstance(node[1], str):
        out.add(node[1])
    for x in node:
        if isinstance(x, (tuple, list)):
            out |= _sh_loop_vars(x, depth + 1)
    return out


def _sh_jumps(node, depth=0):
    """The parse node has break / continue / return / exit."""
    if depth > 40 or not isinstance(node, (tuple, list)):
        return depth > 40
    if node and node[0] == "simple" and node[2] and _sh_lit(node[2][0]) in ("break", "continue", "return", "exit"):
        return True
    return any(_sh_jumps(x, depth + 1) for x in node if isinstance(x, (tuple, list)))


def _sh_same(a, b, skip=()):
    """"""
    va = {k: v for k, v in a.vars.items() if k not in skip}
    vb = {k: v for k, v in b.vars.items() if k not in skip}
    return va == vb and (a.cwd, a.old, a.stack, a.args, a.dead, a.stdin, a.exported) == \
        (b.cwd, b.old, b.stack, b.args, b.dead, b.stdin, b.exported) and \
        {k: id(v) for k, v in a.funcs.items()} == {k: id(v) for k, v in b.funcs.items()}


def _sh_test(argv):
    """Exit status of true / false / : / [ ] / test / [[ ]] on known words; None when
    the expression is not one of the plain forms (file tests, patterns, -a / -o ...)."""
    p, dbl = argv[0], False
    if p in ("true", ":"):
        return True
    if p == "false":
        return False
    if p == "[":
        if argv[-1] != "]":
            return None
        e = argv[1:-1]
    elif p == "[[":                                    # (the parse repeats the "[[" word)
        e, dbl = argv[2:] if argv[1:2] == ["[["] else argv[1:], True
        e = e[:-1] if e and e[-1] == "]]" else e
    elif p == "test":
        e = argv[1:]
    else:
        return None
    neg = False
    while e and e[0] == "!":
        neg, e = not neg, e[1:]
    r = None
    if len(e) == 1:
        r = e[0] != ""
    elif len(e) == 2 and e[0] in ("-z", "-n"):
        r = (e[1] == "") == (e[0] == "-z")
    elif len(e) == 3:
        a, op, b = e
        if op in ("=", "==", "!=") and not (dbl and any(c in b for c in "*?[")):
            r = (a == b) == (op != "!=")
        elif op in ("-eq", "-ne", "-lt", "-le", "-gt", "-ge") and _re.fullmatch(r"-?\d+", a) and _re.fullmatch(r"-?\d+", b):
            x, y = int(a), int(b)
            r = {"-eq": x == y, "-ne": x != y, "-lt": x < y, "-le": x <= y, "-gt": x > y, "-ge": x >= y}[op]
    return None if r is None else r != neg


def _sh_printf(fmt, args):
    """printf FORMAT ARGS with %s / %d / %% conversions and \\n \\t escapes (the format is reused for extra arguments);
    None if the format has other conversions."""
    if fmt is None:
        return None
    fmt = fmt.replace("\\n", "\n").replace("\\t", "\t")
    specs = [m for m in _re.findall(r"%.?", fmt) if m != "%%"]
    if any(m not in ("%s", "%d") for m in specs):
        return None
    out, i = [], 0
    while True:
        def fill(m):
            nonlocal i
            if m.group(0) == "%%":
                return "%"
            v = args[i] if i < len(args) else ""
            i += 1
            if m.group(0) == "%d":
                return v if _re.fullmatch(r"[-+]?\d+", v) else "0" if v == "" else _D
            return v
        out.append(_re.sub(r"%[%sd]", fill, fmt))
        if not specs or i >= len(args) or len(out) > 64:
            break
    return "".join(out)


def _sed_sub(script, lines):
    """sed 's/PAT/REP/[g]' with a literal PAT (no regex operators) and REP (no & or \\n back-references) applied to the
    alternatives of its input lines; None if the script is anything else."""
    m = _re.fullmatch(r"s(.)((?:(?!\1)[^\\.\[\]*^$&]|\\[./\-_])*)\1((?:(?!\1)[^\\&]|\\/)*)\1(g?)", script or "")
    if not m or not m.group(2):
        return None
    pat, rep = _re.sub(r"\\(.)", r"\1", m.group(2)), m.group(3).replace("\\/", "/")
    out = []
    for v in lines:
        if not isinstance(v, str) or _wild(v):
            return None
        out.append(v.replace(pat, rep) if m.group(4) else v.replace(pat, rep, 1))
    return _sh_cap(out) or ("",)


def _sed_args(args):
    """(in_place, scripts, files, ere) of a sed command (expanded single words), or None if it uses options the edit
    model does not cover (-n, -z, -f script files ...)."""
    inplace, scripts, files, ere, i = False, [], [], False, 0
    while i < len(args):
        a = args[i]
        if a == "-e" or a == "--expression":
            if i + 1 >= len(args):
                return None
            scripts.append(args[i + 1])
            i += 2
            continue
        if a.startswith("--expression="):
            scripts.append(a.split("=", 1)[1])
        elif a == "--in-place" or a.startswith("--in-place="):
            inplace = True
        elif a in ("-E", "-r", "--regexp-extended"):
            ere = True
        elif a in ("--posix", "-u", "--unbuffered", "--follow-symlinks"):
            pass
        elif a.startswith("-") and len(a) > 1 and not a.startswith("--"):
            m = _re.fullmatch(r"-([Eru]*)(i(?:\.[^/]*)?)?", a)       # -i, -i.bak, -Ei, -ri, -E
            if not m:
                return None
            inplace = inplace or m.group(2) is not None
            ere = ere or "E" in m.group(1) or "r" in m.group(1)
        elif a.startswith("-"):
            return None
        else:
            files.append(a)
        i += 1
    if not scripts:
        if not files:
            return None
        scripts, files = [files[0]], files[1:]
    return inplace, scripts, files, ere


def _sed_edit(scripts, text, ere=False):
    """sed s<d>PAT<d>REP<d>[g] commands (separated by ; or newlines) applied line by line to a known text. PAT: literal characters, `.` (any character), escaped punctuation, a leading ^ / trailing $;
    REP: literal text, & (the match), escaped punctuation. No *, classes, groups, addresses or other commands: a
    fixed-length pattern keeps the matching linear. None for anything else (the text is then not known)."""
    cmds = []
    for sc in scripts:
        i, n = 0, len(sc)
        while i < n:
            while i < n and sc[i] in " \t\n;":
                i += 1
            if i >= n:
                break
            if sc[i] != "s" or i + 1 >= n or sc[i + 1] in "\\\n" or sc[i + 1].isalnum():
                return None
            d, j, parts = sc[i + 1], i + 2, []
            for _ in range(2):
                toks = []
                while j < n and sc[j] != d:
                    toks.append(sc[j:j + 2] if sc[j] == "\\" and j + 1 < n else sc[j])
                    j += len(toks[-1])
                if j >= n:
                    return None
                parts.append(toks)
                j += 1
            k = j
            while k < n and sc[k] not in ";\n":
                k += 1
            flags = sc[j:k].strip()
            pat, out = [], []
            for x, t in enumerate(parts[0]):
                c = t[-1]
                if len(t) == 2:
                    if c.isalnum() or not ere and c in "(){}+?|":
                        return None
                    pat.append(_re.escape(c))
                elif c == ".":
                    pat.append(".")
                elif c == "^" and x == 0 or c == "$" and x == len(parts[0]) - 1:
                    pat.append(c)
                elif c in "*[]^$\\" or ere and c in "(){}+?|":
                    return None
                else:
                    pat.append(_re.escape(c))
            for t in parts[1]:
                if len(t) == 2:
                    if t[1].isalnum():
                        return None
                    out.append(t[1])
                else:
                    out.append(None if t == "&" else t)
            if flags not in ("", "g") or not pat:
                return None
            cmds.append((_re.compile("".join(pat)), out, flags == "g"))
            i = k
    if not cmds or len(text) > 400_000:
        return None
    lines = text.split("\n")
    for li, line in enumerate(lines):
        if li == len(lines) - 1 and line == "" and li:
            break                                      # (the newline that ends the text is not a line)
        for rx, out, g in cmds:
            line = rx.sub(lambda m, out=out: "".join(m.group(0) if x is None else x for x in out), line, count=0 if g else 1)
        lines[li] = line
    return "\n".join(lines)


_SCRIPT_EXT = _re.compile(r"\.(?:py|sh|bash|js|mjs|pl|rb|php|[rR])$")
_SH_SYSDIRS = ("/usr/", "/bin/", "/sbin/", "/lib", "/opt/", "/etc/", "/proc/", "/sys/", "/dev/", "/snap/")


def _sh_dir(c, d):
    """Directory d entered from c."""
    if d.startswith(("/", _W)):
        return _norm(d)
    return _norm(c.rstrip("/") + "/" + d)


_SH_WRAP = {"nice": ("-n", "--adjustment"), "ionice": ("-c", "-n", "-p", "--class", "--classdata"), "nohup": (),
            "stdbuf": ("-i", "-o", "-e"), "command": (), "builtin": (), "exec": ("-a",), "time": ("-o", "-f", "--output", "--format"),
            "sudo": ("-u", "-g", "-C", "-D", "-h", "-p", "-r", "-t", "-U", "--user", "--group"), "doas": ("-u",), "setsid": (),
            "chrt": (), "taskset": (), "timeout": ("-s", "-k", "--signal", "--kill-after"), "xvfb-run": ("-n", "-s", "-f", "-e", "--server-args"),
            "unbuffer": (), "catchsegv": (), "strace": ("-o", "-e", "-p", "-s"), "ltrace": ("-o",)}
_SH_NOOUT = frozenset(("true", "false", ":", "cd", "pushd", "popd", "export", "read", "set", "unset", "mkdir", "rm", "cp",
                       "mv", "touch", "chmod", "chown", "test", "[", "[[", "local", "declare", "shift", "wait", "sleep",
                       "ln", "rmdir", "trap", "umask", "ulimit", "shopt", "alias", "unalias", "hash", "source", "."))


class _ShWalk:
    """One shell text walked in execution order (see the section comment). events: ("cmd", argv, outs, cwds, pos) with
    argv a tuple of words, each a tuple of alternative shapes, and outs ((op, fd, alternatives), ...) the files its
    redirections write; ("py", codes, cwds, argv, env, pos): Python it runs. files: {absolute path: (text, raw)} that
    the text writes with known contents. cwds: [(start, end, cwds)] per simple command (top-level positions)."""
    MAX_DEPTH = 6
    MAX_EVENTS = 4000

    def __init__(self, resolve=None):
        self.events, self.seen, self.files, self.cwds, self.heredocs = [], set(), {}, [], []
        self.resolve = resolve
        self.complete, self.lists = True, False
        self.budget, self.depth, self.base = 40000, 0, 0
        self.outs = []
        self.files_at = {}           # path -> len(events) when its text in files was set
        self.per = 0                 # loops running their body once per item, nested
        self.per_used = self.coarse = False   # (some loop ran per item; coarse: none may - see walk)
        self.piped = None            # texts a `cat FILE |` before the current pipeline element prints
        self.fd = {}                 # /dev/fd/N of a <(cat FILE) -> FILE
        self.cond = 0                # > 0: inside a branch / loop body that may not run
        self.uncond = set()          # indexes of events of commands that certainly run (if the text runs to them)
        self.at = {}                 # event key -> index
        self.globs = {}              # shape -> the glob text it came from (None: several), see glob_edit

    # -- entry points
    def walk(self, text, cwd, env=None):
        st = _ShState(cwd)
        for k, v in (env or {}).items():
            st.vars[k] = v
        st.exported = frozenset(env or ())
        try:
            self.run_text(text, st, base=0, top=True)
        except _ShStop:
            if self.per_used and not self.coarse:
                # per-item loops ran out of budget (nests of loops): walk the text
                # again with every loop taking all its items at once (the second-pass model), so that the commands
                # after the nest are still walked; bounded: at most two walks
                again = _ShWalk(self.resolve)
                again.coarse = True
                again.walk(text, cwd, env)
                self.__dict__.clear()
                self.__dict__.update(again.__dict__)
                return self
            self.complete = False
        except RecursionError:
            self.complete = False
        return self

    def run_text(self, text, st, base=None, top=False):
        if self.depth > self.MAX_DEPTH:
            self.complete = False
            return st
        toks = _sh_lex(text)
        p = _ShParse(toks)
        try:
            tree = p.parse_list()
            if p.i < len(toks):
                raise _ShErr("trailing")
        except (_ShErr, IndexError, TypeError):
            tree = _ShParse(toks).flat()
            self.complete = False
        if top:
            self.heredocs = [(t[5]["pos"], t[5]["end"]) for t in toks if t[0] == "redir" and t[5]]
        saved, self.base = self.base, base
        self.depth += 1
        try:
            return self.exec(tree, st)
        finally:
            self.depth -= 1
            self.base = saved

    def resolve_text(self, path):
        """Text of a script file: written earlier in this text, else by an earlier step (resolve). None (not known) when a command of this text may have changed it since (sed -i, >>, cp / mv onto
        it, Python writing it: a write whose path spells it out)."""
        path = self.fd.get(path, path)
        if not isinstance(path, str) or self.changed(path, self.files_at.get(path, 0)):
            return None
        if path in self.files:
            return self.files[path][0]
        return self.resolve(path) if self.resolve is not None and not _wild(path) else None

    def changed(self, path, start):
        """A command recorded since event `start` may have written the file (a write whose path spells it out). Each
        event is checked once per file (the scan resumes where the last one stopped: linear in the events). Tradeoff:
        unknown code run earlier in the text is not taken to change the script (see _ev_level)."""
        chk = self.__dict__.setdefault("_chk", {})
        s0, upto, hit, one = chk.get(path, (start, start, False, False))
        if s0 != start:
            upto, hit, one = start, False, False
        if not hit:
            rel = _key(path)
            lvs = [_ev_level(ev, _pp.basename(rel), rel) for ev in self.events[upto:] if ev[0] != "unknown"]
            hit, one = 2 in lvs, one or 1 in lvs
        chk[path] = (start, len(self.events), hit, one)
        # a write through an unknown part in a text that lists files may be this
        # file too (sed -i ... *.py && python3 fix.py), as in _sh_level
        return hit or one and self.lists

    def set_file(self, p, text, raw=None):
        """A file this text writes with a known text (from now on: later commands may change it again)."""
        self.files[p] = (text, raw)
        self.files_at[p] = len(self.events)

    def unknown(self, pos, paths=()):
        """Code the walk cannot see runs here: a script whose text is not known, Python
        or shell code read from stdin, a program given by a variable. The event carries what is known of those files
        (resolve.hint: the texts earlier steps wrote into them, the commands that changed them) for _sh_level."""
        self.complete = False
        hint = getattr(self.resolve, "hint", None)
        paths = [self.fd.get(p, p) for p in paths]
        texts = [hint(p) for p in paths if isinstance(p, str) and not _wild(p)] if hint is not None else []
        self.emit(("unknown", pos, "\n".join(t for t in texts if t)))

    # -- records
    def emit(self, ev):
        key = repr(ev)
        if key not in self.seen:
            self.seen.add(key)
            self.at[key] = len(self.events)
            self.events.append(ev)
            if len(self.events) > self.MAX_EVENTS:
                raise _ShStop
        if not self.cond:
            self.uncond.add(self.at[key])

    def maybe(self, node, st):
        """exec of a part that may not run (a branch, a loop body): its events are not certain."""
        self.cond += 1
        try:
            return self.exec(node, st)
        finally:
            self.cond -= 1

    def put_out(self, out):
        if self.outs:
            self.outs[-1].append(out)

    def tick(self):
        self.budget -= 1
        if self.budget < 0:
            raise _ShStop

    # -- expansion
    def lookup(self, name, st):
        if name in st.vars:
            return st.vars[name]
        if name == "PWD":
            return st.cwd
        if name == "OLDPWD":
            return st.old
        if name == "HOME":
            return (_HOME,)
        if name == "TMPDIR":
            return ("/tmp",)
        if name in ("USER", "LOGNAME"):
            return ("task",)
        if name.isdigit():
            if name == "0":
                return ("bash",)
            i = int(name)
            if st.args is None:
                return (_W,)
            return st.args[i - 1] if i <= len(st.args) else (None,)
        if name in ("@", "*"):
            if st.args is None:
                return (_W,)
            return (" ".join(_sh_single(a) or _W for a in st.args),)
        if name == "#":
            return (str(len(st.args)),) if st.args is not None else (_D,)
        if name in "?$!-":
            return (_D,)
        return (None,)                                  # not set by this command (see _sh_var)

    def var(self, part, st):
        _, name, op, arg, dq = part
        if op == "unk" or not name:
            return (_W,)
        vals, out = self.lookup(name, st), []
        for v in vals:
            if op == "":
                out.append(_W if v is None else v)
            elif op in (":-", "-", ":=", "="):
                if v is None or op in (":-", ":=") and v == "":
                    d = self.join(arg or [], st)
                    out.extend(d)
                    if op in (":=", "="):
                        st.vars[name] = d
                else:
                    out.append(v)
            elif op in (":+", "+"):
                out.extend(self.join(arg or [], st) if v is not None and (op == "+" or v != "") else ("",))
            elif op in (":?", "?"):
                out.append(_W if v is None else v)
            elif op == "len":
                out.append(_D)
            elif op in ("%", "%%", "#", "##"):
                pat = _sh_single(self.join(arg or [], st, glob_ok=True)) if arg else ""
                out.append(_sh_trim(v, pat, op))
            elif op in ("/", "//", "/#", "/%"):
                text = "".join(p[1] for p in (arg or []) if p[0] == "lit")
                pat, _, rep = text.partition("/")
                if v is None or not pat or any(c in pat for c in "*?[") or len(arg or []) != sum(p[0] == "lit" for p in arg or []):
                    out.append(_W)
                else:
                    out.append(v.replace(pat, rep) if op == "//" else v.replace(pat, rep, 1) if op == "/" else
                               (rep + v[len(pat):] if v.startswith(pat) else v) if op == "/#" else
                               (v[:-len(pat)] + rep if v.endswith(pat) else v))
            elif op in ("^^", "^", ",,", ","):
                out.append(_W if v is None or _wild(v) else v.upper() if op == "^^" else v.lower() if op == ",," else
                           v[:1].upper() + v[1:] if op == "^" else v[:1].lower() + v[1:])
            else:
                out.append(_W)
        return _sh_cap(out) or ("",)

    def cmdsub(self, part, st):
        """Output of $(...) / `...` (its commands run in a subshell: their writes count)."""
        self.outs.append([])
        try:
            self.run_text(part[1], st.copy(), base=self.base + part[3] if self.base is not None else None)
        finally:
            lines = self.outs.pop()
        out = [v for o in lines for v in o]
        if any(isinstance(v, str) and _W in v for v in out):
            # the output of a command the walk does not model (awk, tr, a Python
            # print, a file it did not see written) may be any name: like a listing
            self.lists = True
        return _sh_cap(out) if out else ("",)

    def pieces(self, parts, st, split, glob_ok=False):
        """[(kind, values)] of a word's parts: 'alts' alternatives of one text, 'words' several words (brace expansion,
        field splitting)."""
        out = []
        for i, p in enumerate(parts):
            k = p[0]
            if k == "lit":
                t = p[1]
                if not p[2]:
                    if i == 0 and t.startswith("~") and (len(t) == 1 or t[1] == "/"):
                        home = st.vars.get("HOME", (_HOME,))
                        out.append(("alts", tuple((h if h is not None else _HOME) + t[1:] for h in home)))
                        continue
                    if i == 0 and t[:2] in ("~+", "~-") and (len(t) == 2 or t[2] == "/"):
                        out.append(("alts", tuple(c + t[2:] for c in (st.cwd if t[1] == "+" else st.old))))
                        continue                         # ~+ is $PWD, ~- $OLDPWD
                    if split:
                        br = _sh_brace(t)
                        if br is not None:
                            out.append(("words", [self.globbed(w) for w in br]))
                            continue
                        out.append(("alts", (self.globbed(t),)))
                        continue
                    if glob_ok:
                        out.append(("alts", (t,)))
                        continue
                out.append(("alts", (t,)))
            elif k == "var":
                if p[1] in ("@", "*") and p[2] == "" and st.args is not None and split:
                    out.append(("argwords", st.args))
                    continue
                vals = self.var(p, st)
                if split and not p[4]:
                    if len(vals) == 1 and vals[0] is not None and _re.search(r"\s", vals[0]):
                        out.append(("split", [self.globbed(x) for x in vals[0].split()]))
                        continue
                    vals = tuple(self.globbed(v) if any(c in v for c in "*?[") else v for v in vals)
                out.append(("alts", vals))
            elif k == "cmd":
                vals = self.cmdsub(p, st)
                if split and not p[2] and len(vals) == 1 and _re.search(r"\s", vals[0]):
                    out.append(("split", vals[0].split()))
                    continue
                out.append(("alts", vals))
            elif k == "arith":
                out.append(("alts", (_D,)))
            elif k == "proc":
                self.cmdsub(("cmd", p[1], False, p[3]), st)   # its command runs (its writes count)
                # <(cat FILE) reads as FILE (python3 <(cat fix.py), source <(cat f.sh))
                m = _re.fullmatch(r"\s*cat\s+(['\"]?)([\w./+-]+)\1\s*", p[1] or "")
                fd = self.paths((m.group(2),), st) if m else []
                if len(fd) == 1:
                    dev = "/dev/fd/%d" % (63 - len(self.fd))
                    self.fd[dev] = fd[0]
                    out.append(("alts", (dev,)))
                else:
                    out.append(("alts", ("/dev/fd/" + _D,)))
            else:
                out.append(("alts", (_W,)))
        return out

    def globbed(self, t):
        """Unquoted glob characters: the word lists files (an unknown part)."""
        if any(c in t for c in "*?[") and _re.search(r"\*|\?|\[[^\]]+\]", t):
            self.lists = True
            shape = _glob_shape(t)
            self.globs[shape] = t if self.globs.get(shape, t) == t else None
            return shape
        return t

    def glob_edit(self, shape, sa, st):
        """[(path, text, None)] for sed -i on a glob: every file with a known text in the glob's directory that the glob matches gets
        the edit (_sed_edit; None - not known - when it cannot be applied or applying it twice would change the text again:
        the walk may run a loop body twice). Only a glob of the text itself whose directory part is exact; other files the
        glob may match are not scripts the trace knows."""
        import fnmatch
        pat = self.globs.get(shape)
        if not pat or len(st.cwd) != 1 or _wild(st.cwd[0]):
            return []
        d0, b = _pp.dirname(pat), _pp.basename(pat)
        if not b or any(c in d0 for c in "*?[") or _wild(d0) or _wild(b) or _glob_shape(pat) != shape:
            return []
        d = _norm(d0 if d0.startswith("/") else st.cwd[0].rstrip("/") + "/" + d0)
        known = {p for p in self.files if _pp.dirname(p) == d}
        if getattr(self.resolve, "known", None) is not None:
            known.update(self.resolve.known(d))
        out = []
        for p in sorted(known):
            n = _pp.basename(p)
            if not fnmatch.fnmatchcase(n, b) or n.startswith(".") and not b.startswith("."):
                continue
            t = self.resolve_text(p)
            new = _sed_edit(sa[1], t, sa[3]) if t is not None else None
            out.append((p, new if new is not None and _sed_edit(sa[1], new, sa[3]) == new else None, None))
        return out

    def words(self, parts, st, split=True, glob_ok=False):
        """Words (each a tuple of alternatives) of one word token."""
        cur = [("",)]
        for kind, vals in self.pieces(parts, st, split, glob_ok):
            if kind == "alts":
                cur = [_sh_cap(a + b for a in w for b in vals) for w in cur]
            elif kind == "words":
                cur = [_sh_cap(a + v for a in w) for w in cur for v in vals][:32]
            elif kind in ("split", "argwords"):
                vals = [(v,) if isinstance(v, str) else v for v in vals]
                if not vals:
                    continue
                if len(cur) != 1:
                    cur = [(_W,)]
                    continue
                first = _sh_cap(a + b for a in cur[0] for b in vals[0])
                cur = [first] + list(vals[1:])
        quoted = any(p[2] if p[0] in ("lit", "cmd", "arith") else p[4] if p[0] == "var" else False for p in parts)
        literal = any(p[0] == "lit" and p[1] for p in parts)
        return [w for w in cur if w != ("",) or quoted or literal]

    def join(self, parts, st, glob_ok=False):
        """One word without field splitting or globbing (assignments, redirection targets, ${x:-word})."""
        ws = self.words(parts, st, split=False, glob_ok=glob_ok)
        if not ws:
            return ("",)
        if len(ws) == 1:
            return ws[0]
        return _sh_cap(" ".join(x) for x in __import__("itertools").product(*ws))

    def text(self, body, pos, quoted, st):
        """A heredoc body as the command reads it (unquoted delimiter: expanded)."""
        if quoted:
            return (body,)
        return self.join(_sh_heredoc_parts(body, pos), st)

    # -- statements
    def exec(self, node, st):
        self.tick()
        if st.dead:
            return st
        k = node[0]
        if k == "list":
            for item in node[1]:
                st = self.exec(item, st)
                if st.dead:
                    break
            return st
        if k == "andor":
            first = self.exec(node[1], st)
            results, before, after = [first], st, first
            tv = self.truth(node[1], st) if node[2] else None
            for op, p in node[2]:
                if after.dead:
                    break
                if tv is (op == "||"):
                    continue                             # && after a false test / || after a true one: does not run
                q = self.truth(p, after if op == "&&" else before) if tv is not None else None
                tv = q if tv is not None and q is not None else None
                # && : the right side runs after the left one succeeded; || : after it failed (its effects may be missing).
                # tradeoff: the first command of a list is taken to succeed (`cd out &&
                # ...; cmd` runs cmd in out) unless its errors are silenced (cd x 2>/dev/null) or tested ([ -d x ] && cd x)
                inp = after if op == "&&" else _sh_merge([before, after])
                s2 = self.exec(p, inp) if tv is not None else self.maybe(p, inp)
                results.append(s2)
                before, after = inp, s2
            return _sh_merge(results)
        if k == "pipe":
            cmds = node[1]
            if len(cmds) == 1:
                return self.exec(cmds[0], st)
            stdin = st.stdin
            for i, c in enumerate(cmds):                # each element runs in a subshell
                sub = st.copy()
                sub.stdin = stdin
                self.outs.append([])
                # `cat fix.py | python3` / `cat cmds.txt | sh`: the file is the code it reads
                self.piped = self.cat_text(cmds[i - 1], st) if i else None
                try:
                    self.exec(c, sub)
                finally:
                    self.piped = None
                    got = self.outs.pop()
                vals = [v for o in got for v in o]
                stdin = _sh_cap(vals) if vals else ()
            self.put_out(stdin)
            return st
        if k == "simple":
            return self.simple(node, st)
        if k == "sub":
            self.exec(node[1], self.redirected(node[2], st.copy(), node[3]))
            return st
        if k == "group":
            r = self.exec(node[1], self.redirected(node[2], st.copy(), node[3]))
            if r.stdin is not st.stdin:
                r = r.copy()
                r.stdin = st.stdin
            return r
        if k == "if":
            # a test whose result the text decides (if false, [ "$MODE" = x ] with
            # MODE known, [ 0 -eq 1 ]) runs only the branch it selects
            cur, branches, sure = self.redirected(node[3], st, node[4]), [], True
            for cond, body in node[1]:
                sc = self.exec(cond, cur) if sure else self.maybe(cond, cur)
                t = self.truth(cond, cur)
                if t is not False:
                    branches.append(self.exec(body, sc) if sure and t is True else self.maybe(body, sc))
                if t is True:
                    return _sh_merge(branches)
                sure = sure and t is False
                cur = sc
            branches.append((self.exec(node[2], cur) if sure else self.maybe(node[2], cur)) if node[2] is not None else cur)
            return _sh_merge(branches)
        if k == "for":
            name, items, body = node[1], node[2], node[3]
            s0 = self.redirected(node[4], st, node[5])
            if items is None:
                vals = _sh_cap([v for a in s0.args for v in a]) if s0.args else (_W,)
                once = False
            else:
                ws = [w for t in items for w in self.words(t[1], s0)]
                vals = _sh_cap([v for w in ws for v in w]) if ws else ()
                if _W in vals:
                    self.lists = True                    # for f in $(cat list): names from a list
                once = bool(ws) and all(all(p[0] == "lit" for p in t[1]) for t in items)   # runs at least once
            if not vals:
                return s0
            per = 1 < len(vals) <= _SH_CAP and all(isinstance(v, str) for v in vals) and self.per < 3 and not self.coarse
            self.per_used = self.per_used or per
            chain = per and not _sh_jumps(body)

            def bound(s, vs):
                s = s.copy()
                s.vars[name] = vs
                return s

            def run(s):
                if per:
                    self.per += 1
                    try:
                        if chain:
                            states = []
                            for v in vals:
                                s = self.maybe(body, bound(s, (v,)))
                                states.append(s)
                            return _sh_merge(states)
                        return _sh_merge([self.maybe(body, bound(s, (v,))) for v in vals])
                    finally:
                        self.per -= 1
                return self.maybe(body, bound(s, vals))
            s1 = run(s0)
            if chain:
                return s1 if once else _sh_merge([s0, s1])
            if once and len(ws) == 1 and not _wild(vals[0]):
                return s1                                                 # one literal item: one iteration
            same = _sh_same(s1, s0, {name} | _sh_loop_vars(body))       # (inner loops re-bind their own variables)
            s2 = s1 if same else run(_sh_merge([s0, s1]))               # values carried into a later iteration
            return _sh_merge([s1, s2] if once else [s0, s1, s2])
        if k == "while":
            s0 = self.redirected(node[4], st, node[5])
            sc = self.exec(node[1], s0)
            t = self.truth(node[1], s0)
            if t is not None and t == bool(node[3]):
                return sc                                # while false / until true: the body never runs
            s1 = self.maybe(node[2], sc)
            sc2 = self.maybe(node[1], _sh_merge([sc, s1]))
            s2 = self.maybe(node[2], sc2)
            return _sh_merge([sc, s1, s2])
        if k == "case":
            s0 = self.redirected(node[3], st, node[4])
            subj = None
            if node[1] is not None and node[1][0] == "w":
                ws = self.words(node[1][1], s0, split=False)
                subj = _sh_single(ws[0]) if len(ws) == 1 else None
            # a known word selects the first arm whose literal / glob pattern matches
            pick = self.case_arm(node[2], subj, s0) if subj is not None and not _wild(subj) else None
            if pick is not None:
                return self.exec(node[2][pick][1], s0) if pick >= 0 else s0
            branches = [self.maybe(arm[1], s0) for arm in node[2]]
            if not any(_sh_lit(p) == "*" for arm in node[2] for p in arm[0]):
                branches.append(s0)
            return _sh_merge(branches) if branches else s0
        if k == "func":
            st = st.copy()
            st.funcs[node[1]] = node[2]
            return st
        return st                                       # (( arithmetic ))

    def cat_text(self, node, st):
        """Texts of the one file a `cat FILE` pipeline element prints (None if it is anything else)."""
        if node[0] != "simple" or len(node[2]) != 2 or node[1] or node[3] or _sh_lit(node[2][0]) != "cat":
            return None
        paths = self.paths(self.join(node[2][1][1], st.copy()), st)
        texts = [self.resolve_text(p) for p in paths]
        return tuple(texts) if paths and all(t is not None for t in texts) else None

    def truth(self, node, st):
        """the exit status of a condition when its text decides it - true / false / :,
        [ ] / test / [[ ]] comparing words that are known exactly (=, ==, !=, -eq ... -ge, -z, -n), ! and && / || of
        such tests; None otherwise (file tests, commands, unknown words)."""
        k = node[0]
        if k == "list":
            return self.truth(node[1][0], st) if len(node[1]) == 1 else None
        if k == "andor":
            r = self.truth(node[1], st)
            for op, p in node[2]:
                if op == "&&" and r is not False:
                    q = self.truth(p, st)
                    r = q if r is True else False if q is False else None
                elif op == "||" and r is not True:
                    q = self.truth(p, st)
                    r = q if r is False else True if q is True else None
            return r
        if k == "pipe":
            if len(node[1]) != 1:
                return None
            r = self.truth(node[1][0], st)
            return (not r) if r is not None and len(node) > 2 and node[2] else r
        if k != "simple" or not node[2]:
            return None
        if any(p[0] not in ("lit", "var") or p[0] == "var" and p[2] != "" for t in node[2] for p in t[1]):
            return None
        argv = []
        for t in node[2]:
            for w in self.words(t[1], st.copy()):
                v = _sh_single(w)
                if v is None or _wild(v):
                    return None
                argv.append(v)
        return _sh_test(argv)

    def case_arm(self, arms, subj, st):
        """Index of the arm a known word runs (-1: none), or None when a pattern is not known or arms fall through."""
        import fnmatch
        for i, (pats, body, term) in enumerate(arms):
            if term != ";;" and i < len(arms) - 1:
                return None
            for p in pats:
                if any(q[0] not in ("lit", "var") or q[0] == "lit" and q[2] and any(c in q[1] for c in "*?[")
                       for q in p[1]):
                    return None
                alts = self.join(p[1], st.copy(), glob_ok=True)
                if any(a is None or _wild(a) for a in alts):
                    return None
                if any(fnmatch.fnmatchcase(subj, a) for a in alts):
                    return i
        return -1

    def redirected(self, redirs, st, pos):
        """A compound command's redirections: output files are written, input feeds `read`."""
        if not redirs:
            return st
        st = st.copy()
        outs = []
        for op, fd, tgt, info in redirs:
            if info is not None:
                body = self.text(info["body"] or "", info["pos"] + (self.base or 0), info["quoted"], st)
                st.stdin = _sh_cap(x for b in body for x in b.splitlines() if x.strip()) or ("",)
            elif op == "<<<" and tgt is not None:
                st.stdin = self.join(tgt, st)
            elif tgt is not None:
                t = self.join(tgt, st)
                if op in (">", ">>", ">|", "&>", "&>>", "<>") or op == ">&" and not all(x.isdigit() or x == "-" for x in t):
                    outs.append((op, fd, t))
                elif op == "<":
                    st.stdin = None
        if outs:
            self.emit(("cmd", (), tuple(outs), st.cwd, pos))
        return st

    def simple(self, node, st):
        _, assigns, words, redirs, start, end = node
        st = st.copy()
        stdin0 = st.stdin
        pre = []
        for tok in assigns:
            m = _SH_ASSIGN_W.match(tok[1][0][1])
            rest = [("lit", tok[1][0][1][m.end():], False)] + list(tok[1][1:])
            pre.append((m.group(1), m.group(2) == "+", self.join(rest, st)))
        head = _sh_lit(words[0]) if words else None
        if self.base is not None:
            self.cwds.append((self.base + start, self.base + end, st.cwd))
        if head in ("export", "local", "declare", "typeset", "readonly"):
            flags = "".join(_sh_lit(t) or "" for t in words[1:] if (_sh_lit(t) or "").startswith("-"))
            ex = st.exported
            for tok in words[1:]:
                lit0 = tok[1][0][1] if tok[1] and tok[1][0][0] == "lit" and not tok[1][0][2] else ""
                m = _SH_ASSIGN_W.match(lit0)
                if m:
                    rest = [("lit", lit0[m.end():], False)] + list(tok[1][1:])
                    v = self.join(rest, st)
                    st.vars[m.group(1)] = _sh_cap(a + b for a in st.vars.get(m.group(1), ("",)) for b in v) if m.group(2) else v
                    if head == "export" or "x" in flags:
                        ex = ex | {m.group(1)}
                elif _SH_NAME.fullmatch(lit0) and (head == "export" or "x" in flags):
                    ex = ex | {lit0}
            st.exported = ex
            for name, plus, v in pre:
                st.vars[name] = v
            self.put_out(())
            return st
        argv = [w for t in words for w in self.words(t[1], st)]
        outs, heredoc = [], None
        interp = _re.fullmatch(r"python[\d.]*|pypy3?|bash|sh|zsh|dash|ksh", _pp.basename(_sh_single(argv[0]) or "")) \
            if argv else None
        for op, fd, tgt, info in redirs:
            if info is not None:
                body = info["body"] or ""
                heredoc = (self.text(body, info["pos"], info["quoted"], st), body)
                st.stdin = _sh_cap(x for b in heredoc[0] for x in b.splitlines() if x.strip()) or ("",)
            elif op == "<<<" and tgt is not None:
                v = self.join(tgt, st)
                heredoc = (tuple(x + "\n" for x in v), None)
                st.stdin = v
            elif tgt is not None:
                t = self.join(tgt, st)
                if op in (">", ">>", ">|", "&>", "&>>", "<>") or op == ">&" and not all(x.isdigit() or x == "-" for x in t):
                    outs.append((op, fd, t))
                elif op == "<":
                    st.stdin = None
                    if interp and fd in ("", "0"):
                        # python3 < fix.py / bash < cmds.sh: the file is the code; not known:
                        # unknown code from stdin
                        paths = self.paths(t, st)
                        texts = [self.resolve_text(p) for p in paths]
                        if paths and all(x is not None for x in texts):
                            heredoc = (tuple(texts), None)
                        else:
                            st.stdin = (_W,)
        if not argv:
            for name, plus, v in pre:
                st.vars[name] = _sh_cap(a + b for a in st.vars.get(name, ("",)) for b in v) if plus else v
            if outs:
                self.emit(("cmd", (), tuple(outs), st.cwd, self.pos(start)))
            self.put_out(())
            return st
        env = {k: st.vars[k] for k in st.exported if k in st.vars}
        env.update({name: v for name, plus, v in pre})
        r = self.command(argv, env, outs, heredoc, st, self.pos(start))
        if r.stdin is not stdin0:
            r = r.copy()
            r.stdin = stdin0
        return r

    def pos(self, p):
        return self.base + p if self.base is not None else -1

    def command(self, argv, env, outs, heredoc, st, pos):
        """Run one simple command (argv: words of alternatives); returns the state after it."""
        self.tick()
        prog = _sh_single(argv[0])
        stdout = not any(fd in ("", "1") and op in (">", ">>", ">|") or op in ("&>", "&>>") for op, fd, _ in outs)
        if prog is None and argv[0] and all(isinstance(a, str) and not _wild(a) for a in argv[0]):
            # one of several known programs (for x in gs convert; do "$x" ...; done): each of them
            return _sh_merge([self.command([(a,)] + list(argv[1:]), env, outs, heredoc, st, pos) for a in argv[0]])
        if prog is None or _wild(prog):
            if prog is None or prog == _W:
                self.unknown(pos)
            self.emit(("cmd", tuple(argv), tuple(outs), st.cwd, pos))
            self.put_out((_W,) if stdout else ())
            return st
        name = _pp.basename(prog)
        args = argv[1:]
        # wrappers: env VAR=1 cmd, nice -n 5 cmd, timeout 10 cmd, sudo -u x cmd ...
        if name == "env":
            i, cwd0 = 0, st.cwd
            while i < len(args):
                a = _sh_single(args[i])
                if a is None:
                    break
                m = _re.fullmatch(r"([A-Za-z_]\w*)=(.*)", a, _re.S)
                if m:
                    env = dict(env)
                    env[m.group(1)] = (m.group(2),)
                    i += 1
                elif a in ("-u", "--unset", "-C", "--chdir", "-S", "--split-string"):
                    if a in ("-C", "--chdir") and i + 1 < len(args):
                        st = st.copy()
                        st.cwd = tuple(_sh_dir(c, d) for c in st.cwd for d in args[i + 1])
                    i += 2
                elif a.startswith("-"):
                    i += 1
                else:
                    break
            if i >= len(args):
                self.put_out((_W,) if stdout else ())
                return st
            r = self.command(args[i:], env, outs, heredoc, st, pos)
            if r.cwd != cwd0 and st.cwd != cwd0:          # env -C dir: only for that command
                r = r.copy()
                r.cwd = cwd0
            return r
        if name in ("command", "type", "which", "hash", "whereis") and (name != "command" or any(
                _sh_single(a) in ("-v", "-V") for a in args)):
            self.put_out((_W,) if stdout else ())      # command -v x / type x: x does not run
            return st
        if name in _SH_WRAP and args:
            i, takes = 0, _SH_WRAP[name]
            while i < len(args):
                a = _sh_single(args[i])
                if a is None:
                    break
                if a in takes:
                    i += 2
                elif a.startswith("-") and a != "-":
                    i += 1
                elif name == "timeout" and _re.fullmatch(r"[\d.]+[smhd]?", a) or name in ("chrt", "taskset") and \
                        _re.fullmatch(r"[\d,x-]+|0x[0-9a-fA-F]+", a):
                    i += 1
                    if name != "chrt":
                        break
                else:
                    break
            if i < len(args):
                r = self.command(args[i:], env, outs, heredoc, st, pos)
                if name == "exec":
                    r = r.copy()
                    r.dead = "exit"
                return r
        if name in st.funcs and self.depth <= self.MAX_DEPTH:
            s = st.copy()
            saved, s.args = s.args, tuple(args)
            self.depth += 1
            try:
                r = self.exec(st.funcs[name], s)
            finally:
                self.depth -= 1
            r = r.copy()
            r.args = saved
            if r.dead == "return":
                r.dead = False
            return r
        if name in ("cd", "pushd", "popd"):
            st = st.copy()
            if name == "popd":
                if st.stack:
                    st.old, st.cwd, st.stack = st.cwd, st.stack[0], st.stack[1:]
                else:
                    st.old, st.cwd = st.cwd, (_W,)
            else:
                ds = [a for a in args if not (_sh_single(a) or "x").startswith("-") or _sh_single(a) == "-"]
                if not ds:
                    new = st.vars.get("HOME", (_HOME,)) if name == "cd" else (st.stack[0] if st.stack else (_W,))
                elif _sh_single(ds[0]) == "-":
                    new = st.old
                else:
                    new = tuple(_sh_dir(c, d) for c in st.cwd for d in ds[0] if d is not None)
                new = _sh_cap(new, 4)
                if any(fd == "2" or op in ("&>", "&>>") for op, fd, _ in outs):
                    new = _sh_cap(st.cwd + new, 4)       # `cd x 2>/dev/null`: the author expects it may fail
                if name == "pushd":
                    st.stack = (st.cwd,) + st.stack if st.stack is not None else None
                st.old, st.cwd = st.cwd, new
            self.put_out(())
            return st
        if name == "unset":
            st = st.copy()
            for a in args:
                n = _sh_single(a)
                if n and not n.startswith("-"):
                    st.vars[n] = (None,)
            return st
        if name in ("read", "mapfile", "readarray"):
            st = st.copy()
            names, skip = [], False
            for a in args:
                n = _sh_single(a)
                if skip:
                    skip = False
                elif n in ("-a", "-p", "-d", "-n", "-N", "-t", "-u", "-i", "-C", "-c", "-O", "-s"):
                    skip = True
                elif n and not n.startswith("-") and _SH_NAME.fullmatch(n):
                    names.append(n)
            names = names or (["REPLY"] if name == "read" else ["MAPFILE"])
            line = st.stdin if st.stdin is not None and name == "read" else (_W,)
            if _W in line:
                self.lists = True                        # names read from a stream / list file: a listing
            for i, n in enumerate(names):
                st.vars[n] = (line or ("",)) if i == 0 else (_W,)
            self.put_out(())
            return st
        if name in ("set", "shift"):
            st = st.copy()
            if name == "shift":
                k = int(_sh_single(args[0])) if args and (_sh_single(args[0]) or "").isdigit() else 1
                st.args = st.args[k:] if st.args is not None else None
            elif args and (_sh_single(args[0]) == "--" or not (_sh_single(args[0]) or "-").startswith(("-", "+"))):
                st.args = tuple(args[1:] if _sh_single(args[0]) == "--" else args)
            return st
        if name in ("exit", "logout", "return"):
            st = st.copy()
            st.dead = "return" if name == "return" else "exit"
            return st
        if name in ("source", ".") and args:
            texts = [self.resolve_text(p) for p in self.paths(args[0], st)]
            if not texts or any(t is None for t in texts):
                self.unknown(pos, self.paths(args[0], st))
                return st
            s = st.copy()
            if len(args) > 1:
                s.args = tuple(args[1:])
            r = _sh_merge([self.run_text(t, s.copy()) for t in texts])
            r = r.copy()
            r.args = st.args
            if r.dead == "return":
                r.dead = False
            return r
        if name == "eval":
            if all(_sh_single(a) is not None for a in args):
                return self.run_text(" ".join(_sh_single(a) for a in args), st)
            if len(args) == 1 and all(isinstance(a, str) and not _wild(a) for a in args[0]):
                return _sh_merge([self.run_text(a, st.copy()) for a in args[0]])
            self.unknown(pos)
            return st
        if name == "trap" and args:
            self.cond += 1                               # (runs later, if at all)
            try:
                for code in args[0]:
                    self.run_text(code, st.copy())
            finally:
                self.cond -= 1
            return st
        if name in ("bash", "sh", "zsh", "dash", "ksh", "rbash"):
            return self.shell(args, env, heredoc, st, pos)
        if _re.fullmatch(r"python[\d.]*|pypy3?", name):
            return self.python(argv, env, outs, heredoc, st, pos, stdout)
        if name == "xargs":
            return self.xargs(args, env, outs, st, pos)
        if name == "parallel" and any(_sh_single(a) in (":::", "::::") for a in args):
            k = next(i for i, a in enumerate(args) if _sh_single(a) in (":::", "::::"))
            cmd = [a for a in args[:k] if not (_sh_single(a) or "x").startswith("-")]
            items = _sh_cap(v for a in args[k + 1:] for v in a) if _sh_single(args[k]) == ":::" else (_W,)
            if cmd:
                new = [_sh_cap(x.replace("{}", it) if x is not None else x for x in alts for it in items) for alts in cmd]
                if not any("{}" in (x or "") for alts in cmd for x in alts):
                    new = list(cmd) + [items]
                return self.command(new, env, outs, None, st, pos)
        if name == "find":
            return self.find(args, env, outs, st, pos, stdout)
        if name == "printf" and len(args) > 1 and _sh_single(args[0]) == "-v":
            st = st.copy()
            n = _sh_single(args[1])
            if n:
                got = _sh_printf(_sh_single(args[2]), [_sh_single(a) for a in args[3:]]) if len(args) > 2 and \
                    all(_sh_single(a) is not None for a in args[2:]) else None
                st.vars[n] = (got,) if got is not None else (_W,)
            return st
        # a script run by its path (./fix.sh, ./fix.py, /workspace/run.sh) by its #!
        # line; scripts of other interpreters (node fix.js, perl x.pl) are read like their -e code; make runs the
        # Makefile's recipes (not modelled: unknown code)
        if "/" in prog and not prog.startswith(_SH_SYSDIRS):
            paths = self.paths(argv[0], st)
            texts = [self.resolve_text(p) for p in paths]
            if paths and all(t is not None for t in texts):
                first = texts[0].split("\n", 1)[0] if texts[0].startswith("#!") else ""
                words = first[2:].split()
                interp = _pp.basename(words[1] if words[:1] and _pp.basename(words[0]) == "env" and len(words) > 1
                                      else words[0]) if words else "sh"
                if _re.fullmatch(r"python[\d.]*|pypy3?", interp):
                    return self.python([("python3",)] + list(argv), env, outs, heredoc, st, pos, stdout)
                if interp in ("bash", "sh", "zsh", "dash", "ksh"):
                    return self.shell(list(argv), env, heredoc, st, pos)
                argv = [(interp,), ("-e",), tuple(texts)] + list(args)
                name, args = interp, argv[1:]
            else:
                self.unknown(pos, paths)
        elif name in ("perl", "ruby", "node", "php", "Rscript") and heredoc is None and not any(
                _re.fullmatch(r"-\w*[eEr]\w*|--eval", _sh_single(a) or "") for a in args):
            files = [a for a in args if not (_sh_single(a) or "x").startswith("-")]
            if files:
                paths = self.paths(files[0], st)
                texts = [self.resolve_text(p) for p in paths]
                if paths and all(t is not None for t in texts):
                    argv = list(argv) + [("-e",), tuple(texts)]
                else:
                    self.unknown(pos, paths)
        elif name in ("make", "gmake"):
            mf = next((args[i + 1] for i, a in enumerate(args[:-1]) if _sh_single(a) in ("-f", "--file", "--makefile")), None)
            self.unknown(pos, [p for f in ([mf] if mf else [("Makefile",), ("makefile",), ("GNUmakefile",)])
                               for p in self.paths(f, st)])
        # files the command writes with a known text (scripts run later: cat > x.py <<EOF, printf '..' > f.sh)
        text, made = None, []
        if name == "cat" and heredoc is not None and not [a for a in args if not (_sh_single(a) or "").startswith("-")]:
            text = heredoc
        elif name == "echo":
            flags = [a for a in args if _sh_single(a) in ("-n", "-e", "-E", "-ne", "-en")]
            ws = args[len(flags):]
            if all(_sh_single(a) is not None for a in ws):
                t = " ".join(_sh_single(a) for a in ws)
                if any("e" in (_sh_single(f) or "") for f in flags):
                    t = t.replace("\\n", "\n").replace("\\t", "\t")
                text = ((t + ("" if any("n" in (_sh_single(f) or "") for f in flags) else "\n"),), None)
        elif name == "printf" and args and all(_sh_single(a) is not None for a in args):
            got = _sh_printf(_sh_single(args[0]), [_sh_single(a) for a in args[1:]])
            text = ((got,), None) if got is not None else None
        elif name == "tee" and heredoc is not None:
            for a in args:
                for p in self.paths(a, st):
                    if not (_sh_single(a) or "-").startswith("-"):
                        made.append((p, heredoc[0][0], heredoc[1]))
        elif name == "sed" and all(_sh_single(a) is not None for a in args):
            # sed -i with literal s/// commands keeps the text of the file known; so does
            # sed 's/a/b/' fix.py > fix2.py (an edit it cannot follow leaves the file unknown, as before)
            sa = _sed_args([_sh_single(a) for a in args])
            if sa is not None and sa[0]:
                for f in sa[2]:
                    for p in self.paths((f,), st):
                        t = self.resolve_text(p)
                        made.append((p, _sed_edit(sa[1], t, sa[3]) if t is not None else None, None))
                    if _wild(f) and f in self.globs:
                        made += self.glob_edit(f, sa, st)
            elif sa is not None and len(sa[2]) == 1:
                ps = self.paths((sa[2][0],), st)
                t = self.resolve_text(ps[0]) if len(ps) == 1 else None
                got = _sed_edit(sa[1], t, sa[3]) if t is not None else None
                text = ((got,), None) if got is not None else None
        elif name in ("cp", "mv") and len(args) == 2 and not any((_sh_single(a) or "-").startswith("-") for a in args) \
                and _SCRIPT_EXT.search(_sh_single(args[0]) or ""):
            # a copy of a script keeps its text (cp fix.py run.py; python3 run.py)
            src, dst = self.paths(args[0], st), self.paths(args[1], st) or self.shape_key(args[1], st)
            if len(src) == 1 and len(dst) == 1:
                t = self.resolve_text(src[0])
                made += [(dst[0], t, None), (dst[0].rstrip("/") + "/" + _pp.basename(src[0]), t, None)]
        if text is not None:
            for op, fd, t in outs:
                if fd in ("", "1") and op in (">", ">|", ">>"):
                    for p in self.paths(t, st):
                        if op == ">>":
                            prev = self.resolve_text(p)
                            made.append((p, prev + text[0][0] if prev is not None and len(text[0]) == 1 else None, None))
                        elif len(text[0]) == 1:
                            made.append((p, text[0][0], text[1]))
        if heredoc is not None and name in ("perl", "ruby", "node", "php", "Rscript", "R") and \
                not [a for a in args if not (_sh_single(a) or "x").startswith("-")]:
            argv = list(argv) + [("-e",), heredoc[0]]   # perl <<'EOF' ... EOF: the body is its code
        self.emit(("cmd", tuple(argv), tuple(outs), st.cwd, pos))
        for p, t, raw in made:                         # after the command that wrote them (resolve_text / changed)
            self.set_file(p, t, raw)
        self.put_out(self.output(name, args, st) if stdout else ())
        if name == "ls":
            self.lists = True
        return st

    def shape_key(self, alts, st):
        """[absolute shape] of a one-alternative word with unknown parts in a known directory."""
        if len(alts) == 1 and isinstance(alts[0], str) and _wild(alts[0]) and len(st.cwd) == 1 and not _wild(st.cwd[0]):
            return [_sh_dir(st.cwd[0], alts[0])]
        return []

    def paths(self, alts, st):
        """Absolute paths of a word (only exact ones)."""
        out = []
        for a in alts:
            for c in st.cwd:
                if a is not None and not _wild(a) and not _wild(c):
                    out.append(_sh_dir(c, a))
        return out

    def output(self, name, args, st):
        """What a command prints (shapes of its lines / words): echo, printf, pwd, basename, dirname, realpath, ls,
        mktemp, and filters that pass their input on; anything else is unknown."""
        one = [a for a in args if not (_sh_single(a) or "x").startswith("-")]
        if name == "echo":
            return _sh_cap(v for a in args if _sh_single(a) not in ("-n", "-e", "-E", "-ne", "-en") for v in a) or ("",)
        if name == "printf" and args:
            fmt = _sh_single(args[0])
            if fmt is not None and "%" not in fmt.replace("%%", ""):
                return _sh_cap(x for x in fmt.replace("\\n", "\n").split("\n") if x) or ("",)
            if fmt is not None and fmt.replace("\\n", "\n").strip() in ("%s", "%s %s"):
                return _sh_cap(v for a in args[1:] for v in a) or ("",)
            got = _sh_printf(fmt, [_sh_single(a) for a in args[1:]]) if all(_sh_single(a) is not None for a in args[1:]) \
                else None                                # printf "%s.png" map
            if got is not None:
                return _sh_cap(x for x in got.split("\n") if x) or ("",)
            return (_W,)
        if name == "pwd":
            return st.cwd
        if name == "dirname" and one:
            return _sh_cap((_dirname(v) or ".") for a in one for v in a)
        if name == "basename" and one:
            suf = _sh_single(one[1]) if len(one) > 1 else None
            return _sh_cap((_basename(v)[:-len(suf)] if suf and _basename(v).endswith(suf) else _basename(v)) for v in one[0])
        if name in ("realpath", "readlink") and one and (name == "realpath" or any(_sh_single(a) in ("-f", "-m", "-e") for a in args)):
            return _sh_cap(_sh_dir(c, v) for v in one[-1] for c in st.cwd)
        if name == "ls":
            if any("l" in (_sh_single(a) or "")[1:] for a in args if (_sh_single(a) or "").startswith("-")):
                return (_W,)
            dflag = any("d" in (_sh_single(a) or "")[1:] for a in args if (_sh_single(a) or "").startswith("-"))
            if not one:
                return (_W,)
            return _sh_cap((v if dflag or _wild(v) or _re.search(r"\.\w{1,5}$", v) else _W) for a in one for v in a)
        if name == "mktemp":
            d = "/tmp" if any(_sh_single(a) in ("-t", "--tmpdir") for a in args) or not one else None
            t = _sh_single(one[0]) if one else None
            if t:
                t = _re.sub(r"X{3,}", _W, t)
                return (_sh_dir(st.cwd[0] if d is None else d, t),)
            return ("/tmp/tmp" + _W,)
        if name in ("cat", "sort", "uniq", "head", "tail", "tac", "shuf", "grep", "egrep", "fgrep", "rg") and \
                (not one or name in ("grep", "egrep", "fgrep", "rg") and len(one) == 1):
            return st.stdin if st.stdin is not None else (_W,)
        if name in ("cat", "sort", "uniq", "head", "tail") and len(one) == 1:
            # a list the command wrote itself
            ps = self.paths(one[0], st)
            t = self.resolve_text(ps[0]) if len(ps) == 1 else None
            if t is not None:
                return _sh_cap(x for x in t.split("\n") if x.strip()) or ("",)
        if name == "sed" and len(one) == 1 and st.stdin not in (None, ()) and _sh_single(one[0]) is not None:
            # echo "$f" | sed 's/_fixed//': a literal substitution on known input
            got = _sed_sub(_sh_single(one[0]), st.stdin)
            if got is not None:
                return got
        if name in ("seq", "wc", "expr", "bc", "nproc"):
            return (_D,)
        if name in _SH_NOOUT:
            return ()
        return (_W,)

    def shell(self, args, env, heredoc, st, pos):
        i, code = 0, None
        while i < len(args):
            a = _sh_single(args[i])
            if a is None:
                break
            if a in ("-o", "+o", "-O", "+O", "--rcfile", "--init-file"):
                i += 2
                continue
            if a.startswith("-") and a not in ("-", "--"):
                if "c" in a[1:] and not a.startswith("--"):
                    code = i + 1
                    break
                i += 1
                if "s" in a[1:] and not a.startswith("--"):
                    i = len(args)                        # sh -s args: the code is stdin, the rest are $1 ...
                    break
                continue
            break
        sub = st.copy()
        for k, v in env.items():
            sub.vars[k] = v
        if code is not None:
            if code >= len(args):
                return st
            rest = args[code + 1:]
            sub.args = tuple(rest[1:])
            for c in args[code]:
                self.run_text(c, sub.copy())
            return st
        if i < len(args) and _sh_single(args[i]) not in ("-", "--"):
            texts = [self.resolve_text(p) for p in self.paths(args[i], st)]
            if not texts or any(t is None for t in texts):
                self.unknown(pos, self.paths(args[i], st))
                return st
            sub.args = tuple(args[i + 1:])
            for t in texts:
                self.run_text(t, sub.copy())
            return st
        if heredoc is not None or self.piped is not None:
            for t in heredoc[0] if heredoc is not None else self.piped:
                self.run_text(t, sub.copy())
            return st
        if st.stdin not in (None, ()):
            self.unknown(pos)                            # echo "..." | bash: code from stdin
        return st

    def python(self, argv, env, outs, heredoc, st, pos, stdout):
        args, i, codes, rest, arg0 = argv[1:], 0, None, [], None
        while i < len(args):
            a = _sh_single(args[i])
            if a is None:
                break
            # bundled flags (python3 -Bc "...", -um mod), code attached (-c"...")
            flag = _re.fullmatch(r"-([bBdEhiIOqsSuvx]*)([cm])(.*)", a, _re.S)
            if flag and flag.group(2) == "c" and (flag.group(3) or i + 1 < len(args)):
                codes, rest, arg0 = ((flag.group(3),), args[i + 1:], ("-c",)) if flag.group(3) else \
                    (args[i + 1], args[i + 2:], ("-c",))
                break
            if flag and flag.group(2) == "m":
                mod = flag.group(3) or (_sh_single(args[i + 1]) if i + 1 < len(args) else None)
                after = args[i + 1:] if flag.group(3) else args[i + 2:]
                cands = [p for c in st.cwd for p in (_sh_dir(c, mod.replace(".", "/") + ".py"),
                                                     _sh_dir(c, mod.replace(".", "/") + "/__main__.py"))
                         if not _wild(c)] if mod and _re.fullmatch(r"[\w.]+", mod) else []
                texts = [t for t in (self.resolve_text(p) for p in cands) if t]
                if texts:                                # python3 -m mymodule: a module the run wrote in the cwd
                    codes, rest, arg0 = tuple(texts[:1]), after, (mod,)
                    break
                hint = getattr(self.resolve, "hint", None)
                if hint is not None and any(hint(p) for p in cands) or any(p in self.files for p in cands):
                    self.unknown(pos, cands)             # a module the run wrote, text not known
                self.emit(("cmd", tuple(argv), tuple(outs), st.cwd, pos))
                self.put_out((_W,) if stdout else ())
                return st
            if a in ("-W", "-X", "--check-hash-based-pycs"):
                i += 2
                continue
            if a.startswith("-") and a != "-":
                i += 1
                continue
            if a in ("-", "/dev/stdin"):
                rest, arg0 = args[i + 1:], ("-",)
                break
            texts = [(p, self.resolve_text(p)) for p in self.paths(args[i], st) or
                     [k for k in self.shape_key(args[i], st) if k in self.files]]
            if not texts or any(t is None for _, t in texts):
                self.unknown(pos, self.paths(args[i], st))
                self.emit(("cmd", tuple(argv), tuple(outs), st.cwd, pos))
                return st
            codes, rest, arg0 = tuple(t for _, t in texts), args[i + 1:], args[i]
            break
        if codes is None:
            if heredoc is not None:
                codes = heredoc[0]
                arg0 = arg0 or ("",)
            elif self.piped is not None:
                codes, arg0 = self.piped, arg0 or ("-",)
            elif st.stdin not in (None, ()):
                self.unknown(pos)                        # echo "..." | python3: code from stdin
                return st
            else:
                return st
        envd = tuple(sorted(env.items()))
        self.emit(("py", tuple(codes), st.cwd, (arg0,) + tuple(rest), envd, pos))
        self.emit(("cmd", (), tuple(outs), st.cwd, pos)) if outs else None
        self.put_out((_W,) if stdout else ())
        return st

    def xargs(self, args, env, outs, st, pos):
        i, ph, from_file = 0, None, False
        while i < len(args):
            a = _sh_single(args[i])
            if a is None:
                break
            if a in ("-I", "--replace") and i + 1 < len(args):
                ph, i = _sh_single(args[i + 1]), i + 2
            elif a.startswith("-I"):
                ph, i = a[2:], i + 1
            elif a.startswith("--replace="):
                ph, i = a.split("=", 1)[1], i + 1
            elif a == "-i" or a.startswith("-i") and len(a) > 2 and not a[2:].isalpha():
                ph, i = (a[2:] or "{}"), i + 1
            elif a in ("-a", "--arg-file"):
                from_file, i = True, i + 2
            elif a in ("-n", "-L", "-P", "-d", "-s", "-E", "-e", "--max-args", "--max-procs", "--delimiter", "--max-lines"):
                i += 2
            elif a.startswith("-"):
                i += 1
            else:
                break
        cmd = list(args[i:]) or [("echo",)]
        items = (_W,) if from_file or st.stdin is None else (st.stdin or ("",))
        if from_file:
            f = next((self.files.get(p) for p in self.paths(args[args.index(next(a for a in args if _sh_single(a) in
                                                                               ("-a", "--arg-file"))) + 1], st)), None)
            if f is not None and f[0] is not None:
                items = _sh_cap(x for x in f[0].split() if x) or ("",)
        if _W in items:
            self.lists = True                            # names from a list file / stream: a listing
        if ph:
            new = [_sh_cap(x.replace(ph, it) if x is not None else x for x in alts for it in items) for alts in cmd]
        else:
            new = cmd + [items]
        return self.command(new, env, outs, None, st, pos)

    def find(self, args, env, outs, st, pos, stdout):
        i, roots = 0, []
        while i < len(args) and _sh_single(args[i]) is not None and not _sh_single(args[i]).startswith(("-", "(", "!", ")")):
            roots.append(args[i])
            i += 1
        roots = roots or [(".",)]
        pats, paths, maxd, acts, outs = [], [], None, [], list(outs)
        while i < len(args):
            a = _sh_single(args[i])
            if a in ("-name", "-iname") and i + 1 < len(args):
                pats.append(args[i + 1])
                i += 2
            elif a in ("-path", "-ipath", "-wholename", "-iwholename") and i + 1 < len(args):
                paths.append(args[i + 1])
                i += 2
            elif a == "-maxdepth" and i + 1 < len(args):
                maxd, i = _sh_single(args[i + 1]), i + 2
            elif a in ("-exec", "-execdir", "-ok", "-okdir"):
                j, sub = i + 1, []
                while j < len(args) and _sh_single(args[j]) not in (";", "+"):
                    sub.append(args[j])
                    j += 1
                acts.append((a, sub))
                i = j + 1
            elif a == "-delete":
                acts.append((a, []))
                i += 1
            elif a in ("-fprint", "-fprint0", "-fls", "-fprintf") and i + 1 < len(args):
                outs.append((">", "", args[i + 1]))
                i += 3 if a == "-fprintf" else 2
            else:
                i += 1
        names = [_glob_shape(v) for p in pats for v in p if v is not None] or [_W]
        found = [_join([r, n]) if maxd in ("0", "1") else _join([r, _W + "/" + n]) for rr in roots for r in rr if r for n in names]
        if paths and not pats and "-prune" not in [_sh_single(a) for a in args]:
            found = [_glob_shape(v) for p in paths for v in p if v is not None]
        found = _sh_cap(found)
        self.lists = True
        for act, sub in acts:
            if act == "-delete":
                self.emit(("cmd", (("rm",), found), (), st.cwd, pos))
                continue
            if not sub:
                continue
            s2 = st
            if act in ("-execdir", "-okdir"):
                s2 = st.copy()
                s2.cwd = _sh_cap([_sh_dir(c, _dirname(f) or ".") for c in st.cwd for f in found], 4)
                items = tuple("./" + _basename(f) for f in found)
            else:
                items = found
            new = [_sh_cap(x.replace("{}", it) if x is not None else x for x in alts for it in items) for alts in sub]
            self.outs.append([])
            try:
                self.command(new, env, [], None, s2, pos)
            finally:
                self.outs.pop()
        self.emit(("cmd", (("find",),), tuple(outs), st.cwd, pos)) if outs else None
        self.put_out(found if stdout and not any(a == "-delete" or a.startswith("-exec") for a, _ in acts) else
                     ((_W,) if stdout else ()))
        return st

    def span_at(self, pos):
        """(start, end) of the innermost simple command at a position of the top-level text (or the last one before)."""
        best = None
        for a, b, _ in self.cwds:
            if a <= pos <= b and (best is None or b - a < best[1] - best[0]):
                best = (a, b)
        if best is None:
            before = [(a, b) for a, b, _ in self.cwds if a <= pos]
            best = max(before) if before else None
        return best

    def cwd_at(self, pos):
        """The working directory of the command at a position of the top-level text ('/..', _W if not known, None if no
        command was recorded)."""
        sp = self.span_at(pos)
        if sp is None:
            return None
        cs = {c for a, b, c2 in self.cwds if (a, b) == sp for c in c2}
        return next(iter(cs)) if len(cs) == 1 else _W

    def py_at(self, pos):
        """The ("py", ...) record of the Python command at a position (several runs of it: their codes together)."""
        sp = self.span_at(pos)
        evs = [ev for ev in self.events if ev[0] == "py" and sp is not None and ev[5] == sp[0]]
        if not evs:
            return None
        return ("py", _sh_cap([c for ev in evs for c in ev[1]], 4)) + evs[0][2:]


_SH_WALKS = {}


def _sh_walk(cmd, cwd="/workspace", resolve=None, env=None):
    """_ShWalk of a shell text (cached when it reads no files of earlier steps)."""
    key = (cmd, cwd, tuple(sorted((env or {}).items())))
    if resolve is None and key in _SH_WALKS:
        return _SH_WALKS[key]
    w = _ShWalk(resolve).walk(cmd, cwd, env)
    if resolve is None:
        if len(_SH_WALKS) > 3000:
            _SH_WALKS.clear()
        _SH_WALKS[key] = w
    return w


def _sh_variants(words, cap=24):
    """Combinations of the alternatives of a command's words (too many: words with alternatives become unknown)."""
    import itertools
    total = 1
    for w in words:
        total *= max(1, len(w))
    if total > cap:
        words = [w if len(w) == 1 else _sh_cap(w, 1) for w in words]
    return [list(x) for x in itertools.product(*[w or ("",) for w in words])]


_SH_O_WRITERS = frozenset(("sort", "gcc", "cc", "clang", "g++", "pandoc", "exiftool", "jpegtran", "optipng", "pngquant",
                           "cwebp", "dwebp", "gs", "inkscape", "rsvg-convert", "openssl", "iconv", "qpdf", "pdftk",
                           "img2pdf", "gif2webp", "avifenc", "heif-convert", "vips", "cjpeg", "djpeg", "pngcrush",
                           "base64", "uudecode", "xz", "zstd", "wkhtmltoimage", "wkhtmltopdf", "chromium",
                           "google-chrome", "dot", "plantuml", "mmdc", "convert-im6.q16", "tesseract", "zbarimg"))
_SH_O_FLAGS = ("-o", "--output", "-out", "--out", "-outfile", "--outfile", "--output-file", "--export-filename", "-O")
_PDFTO_OPTS = frozenset(("-f", "-l", "-r", "-rx", "-ry", "-scale-to", "-scale-to-x", "-scale-to-y", "-x", "-y", "-W", "-H",
                         "-sz", "-opw", "-upw", "-jpegopt", "-tiffcompression", "-freetype", "-thinlinemode", "-aa",
                         "-aaVector", "-displayprofile", "-defaultgrayprofile", "-defaultrgbprofile", "-paper",
                         "-paperw", "-paperh", "-icc"))


def _sh_writes_level(av, cwd, base, rel, members):
    """0 / 1 / 2 (_path_level) for the files one simple command (expanded words av) may write."""
    best = [0]

    def named(t, listing=False):
        if not isinstance(t, str) or not t or t == "-":
            return 0
        lv = _path_level(t, base, rel, cwd)
        lv = 2 if listing and lv == 1 else lv
        if lv > best[0]:
            best[0] = lv
        return lv
    if not av or not isinstance(av[0], str):
        return 0
    prog = _pp.basename(av[0])
    toks = list(av)
    if (prog == "gm" or prog == "magick" and toks[1:2] in (["mogrify"], ["identify"], ["convert"], ["montage"],
                                                             ["compare"], ["composite"])) and len(toks) > 1:
        toks = toks[1:]
        prog = toks[0]
    args = [t for t in toks[1:] if isinstance(t, str)]
    if prog in ("tar", "bsdtar", "gtar", "unzip", "7z", "7za", "7zr", "zip") or (
            _re.match(r"python[\d.]*$", prog) and "-m" in args and "zipfile" in args):
        return max(best[0], _archive_level([prog] + args, named, members, cwd))
    if prog in ("cp", "mv", "install", "ln", "rsync"):
        tdir = args[args.index("-t") + 1] if "-t" in args and args.index("-t") + 1 < len(args) else \
            next((t.split("=", 1)[1] for t in args if t.startswith("--target-directory=")), None)
        opt_arg = {"rsync": ("-e", "--rsh", "--exclude", "--include", "--filter", "-f", "--files-from", "--log-file"),
                   "install": ("-m", "--mode", "-o", "--owner", "-g", "--group", "-S", "--suffix")}.get(prog, ("-S", "--suffix"))
        pos_args, skip = [], False
        for t in args:
            if skip:
                skip = False
            elif t in opt_arg:
                skip = True
            elif not t.startswith("-") and t != tdir and not (prog == "rsync" and _re.match(r"[\w.-]+@?[\w.-]*:", t)):
                pos_args.append(t)
        dest, srcs = (tdir, pos_args) if tdir else (pos_args[-1], pos_args[:-1]) if len(pos_args) >= 2 else (None, [])
        if not dest:
            return best[0]
        recursive = prog == "rsync" or any(t in ("-r", "-R", "-a", "--recursive", "--archive") or (
            t.startswith("-") and not t.startswith("--") and any(c in t for c in "rRa")) for t in args)
        # copying the file itself cannot change it (onto itself: an error; anywhere else: another file)
        itself = [x for x in srcs if prog != "mv" and not _wild(x) and _W not in cwd and _path_level(x, base, rel, cwd) == 2]
        if not tdir and len(itself) < len(srcs) or not srcs:
            named(dest)                                # the destination as a file
        if prog == "mv":
            for x in srcs:
                named(x)                               # the file moved away
        for x in srcs:                                 # into a directory: <dir>/<source name>
            if x in itself:
                continue
            x0 = x.rstrip("/")
            bn = _basename(x0)
            if recursive and (bn in (".", "") or prog == "rsync" and x.endswith("/")):
                named(_join([dest, _W]), listing=True)
            elif recursive:
                named(_join([dest, bn, _W]), listing=True)
            if bn not in (".", ""):
                named(_join([dest, bn]), listing=_wild(bn))
        return best[0]
    if prog in ("convert", "magick", "ffmpeg", "montage", "compare", "composite") and not (
            prog == "magick" and len(toks) > 1 and toks[1] in ("identify",)):
        outs = [toks[-1]] + [toks[i + 1] for i, t in enumerate(toks[:-1]) if t in ("-write", "+write")]
        if prog == "ffmpeg":
            # options may follow the output (-hide_banner, -loglevel error): every word
            # that is not an option or an input (-i x) may be an output (option values are other names)
            outs = [t for i, t in enumerate(toks[1:], 1) if not t.startswith("-") and toks[i - 1] != "-i"]
        for t in outs:                                 # PNG:map.png - an ImageMagick format prefix
            named(_re.sub(r"^[A-Za-z0-9]{2,8}:(?!//)", "", t))
    if prog == "dd":
        for t in args:
            if t.startswith("of="):
                named(t[3:])
    # bundled short flags (gzip -dfk, -dc)
    short = "".join(t[1:] for t in args if t.startswith("-") and not t.startswith("--"))
    if prog in ("gunzip", "bunzip2", "unxz", "unzstd", "unlzma") or prog in ("gzip", "bzip2", "xz", "zstd", "lzma") and (
            "d" in short or "--decompress" in args):
        if "c" not in short and "--stdout" not in args and "--to-stdout" not in args:
            for t in args:
                if not t.startswith("-"):
                    named(_re.sub(r"\.(?:gz|bz2|xz|zst|z|lzma)$", "", t))
    if prog in ("pdftoppm", "pdftocairo"):
        # `pdftoppm [opts] doc.pdf ROOT` writes ROOT-<n>.<ext>, -singlefile ROOT.<ext>
        pos = [t for i, t in enumerate(args) if not t.startswith("-") and not (i and args[i - 1] in _PDFTO_OPTS)]
        if len(pos) >= 2:
            for ext in (".png", ".jpg", ".tif", ".ppm", ".pgm", ".pbm", ".svg", ".pdf", ".ps", ".eps"):
                named(pos[-1] + ext)
                named(pos[-1] + "-" + _D + ext)
    if prog == "mogrify" and any(t in ("-format", "-path") for t in args):
        return best[0]                                 # mogrify -format jpg / -path dir: other files
    if prog in ("mogrify", "rm", "truncate", "touch", "unlink", "shred", "tee", "sponge"):
        for t in args:
            if not t.startswith("-") or t == "-":
                named(t, listing=prog == "mogrify")
    if prog in ("sed", "perl", "ruby") and any(t.startswith("-i") or prog != "sed" and _re.fullmatch(r"-\w*i\w*", t) for t in args):
        for t in args:
            if not t.startswith("-"):
                named(t)
    if prog in ("perl", "ruby", "node", "php", "Rscript", "R", "awk", "gawk"):
        for i, t in enumerate(args):                   # open(my $o, ">", "map.png") / print > "map.png" in -e code
            if i and args[i - 1] in ("-e", "-E", "-r", "--eval") or prog in ("awk", "gawk") and not t.startswith("-"):
                for m in _re.finditer(r">\|?\s*(?:['\"]\s*,\s*)?(['\"]?[^\s'\";|&<>)]+)", t):
                    named(m.group(1).strip("'\""))
                if prog == "perl":
                    t = _re.sub(r"\bopen\s*\(?\s*(?:my\s+)?[$\w]+\s*,\s*(?:(['\"])<[^'\"]*\1\s*,\s*(['\"])[^'\"]*\2|"
                                r"(['\"])<[^'\"]*\3)", " ", t)
                    # open(FH, "f") - two arguments, no mode character - reads too; so do
                    # file tests (-s "f") and stat
                    t = _re.sub(r"\bopen\s*\(?\s*(?:my\s+)?[$\w]+\s*,\s*(['\"])(?!\s*[<>+|])[^'\"|]*\1\s*(?=\)|$|;|\bor\b|\|\||\band\b|&&)"
                                r"|(?<![\w$])-[erwxofszdlpSbcugktTBAMC]\s*\(?\s*(['\"])[^'\"]*\2|\bl?stat\s*\(?\s*(['\"])[^'\"]*\3", " ", t)
                elif prog == "node":
                    t = _re.sub(r"\b(?:readFileSync|readFile|createReadStream|existsSync|statSync|lstatSync|accessSync"
                                r"|stat|lstat|access|exists)\s*\(\s*(['\"])[^'\"]*\1"
                                r"|\bopenSync\s*\(\s*(['\"])[^'\"]*\2\s*(?:,\s*(['\"])r\3\s*)?\)", " ", t)
                if prog in ("perl", "node") or prog not in ("awk", "gawk") and _re.search(
                        r"\b(?:(?:open|write\w*|save\w*|ggsave|copy\w*|rename\w*|move|unlink|imwrite|file\.copy|cp|mv|system|"
                        r"exec)\b|(?:png|jpeg)\s*\()|(?:open|write|save|copy|rename|move|unlink|link|truncate|append|put|"
                        r"png|jpeg)\w*\s*\(", t):
                    for m in _re.finditer(r"(['\"])([^'\"\n]+)\1", t):
                        if _name_in(m.group(2), base):
                            # (a perl two-argument open's mode goes with the name: "+<map.png", ">> map.png")
                            named(_re.sub(r"^\s*[+<>]+\s*|\s*\|\s*$", "", m.group(2)) if prog == "perl" else m.group(2))
    if prog == "curl":
        odir, o, remote = "", [], False
        for i, t in enumerate(args):
            if t in ("-o", "--output") and i + 1 < len(args):
                o.append(args[i + 1])
            elif t.startswith("--output="):
                o.append(t.split("=", 1)[1])
            elif t == "--output-dir" and i + 1 < len(args):
                odir = args[i + 1]
            elif t in ("-O", "--remote-name", "--remote-name-all") or _re.fullmatch(r"-[a-zA-Z]*O[a-zA-Z]*", t):
                remote = True
        for x in o:
            named(_join([odir, x]) if odir else x)
        if remote:
            for t in args:
                if _re.match(r"[a-z]+://", t):
                    named(_join([odir, _basename(t.split("?")[0]) or _W]) if odir else _basename(t.split("?")[0]) or _W)
    if prog == "wget":
        odir, o = "", None
        for i, t in enumerate(args):
            if t in ("-O", "--output-document") and i + 1 < len(args):
                o = args[i + 1]
            elif t.startswith("--output-document="):
                o = t.split("=", 1)[1]
            elif t in ("-P", "--directory-prefix") and i + 1 < len(args):
                odir = args[i + 1]
        if o:
            named(o)
        else:
            for t in args:
                if _re.match(r"[a-z]+://", t):
                    named(_join([odir, _basename(t.split("?")[0]) or _W]) if odir else _basename(t.split("?")[0]) or _W)
    if prog in _SH_O_WRITERS:
        for i, t in enumerate(args):
            if t in _SH_O_FLAGS and i + 1 < len(args):
                named(args[i + 1])
            m = _re.match(r"(?:--output|--outfile|--export-filename|-sOutputFile|-o)=(.+)", t)
            if m:
                named(m.group(1))
    return best[0]


def _archive_level(toks, named, members, cwd):
    """tar / unzip / 7z / python -m zipfile extraction (members land under -C / --directory / -d / -o; without a member
    list every member may: a listing) and archive creation (-c / -r / zip / 7z a / zipfile -c write the archive)."""
    prog = toks[0]
    dest, archive, mem, extract, strip, create, unknown = ".", None, [], False, False, False, False
    stdout = False                                     # tar -xO / --to-stdout: members go to stdout
    if prog in ("tar", "bsdtar", "gtar"):
        expect = None
        takes = {"-T": "list", "--files-from": "list", "-X": "skip", "--exclude-from": "skip", "--transform": "list",
                 "--xform": "list", "-b": "skip", "-H": "skip", "-K": "skip", "-N": "skip", "-g": "skip", "-V": "skip",
                 "-I": "skip", "--use-compress-program": "skip", "--exclude": "skip", "-L": "skip", "--owner": "skip",
                 "--group": "skip", "--mode": "skip", "--format": "skip", "--strip-components": "strip"}
        for i, t in enumerate(toks[1:]):
            if expect:
                if expect == "C":
                    dest = t
                elif expect == "f":
                    archive = t
                elif expect == "list":
                    unknown = True                     # -T list / --transform: the names are not known
                elif expect == "strip":
                    strip = True
                expect = None
            elif t.startswith("--"):
                extract = extract or t in ("--extract", "--get")
                stdout = stdout or t == "--to-stdout"
                create = create or t in ("--create", "--append", "--update", "--concatenate")
                strip = strip or t.startswith("--strip")
                key, _, val = t.partition("=")
                if key in ("--files-from", "--transform", "--xform") or key == "--null":
                    unknown = unknown or key != "--null"
                if val:
                    if key == "--file":
                        archive = val
                    elif key == "--directory":
                        dest = val
                elif key in ("--directory", "--file"):
                    expect = "C" if key == "--directory" else "f"
                elif key in takes:
                    expect = takes[key]
            elif t.startswith("-") or (i == 0 and _re.fullmatch(r"[A-Za-z]+", t)):
                flags = t.lstrip("-")                  # a bundle: -xzf a.tar, xvf a.tar, -C dir, -Cdir, -T list
                extract = extract or "x" in flags
                stdout = stdout or "O" in flags.split("C")[0].split("f")[0]
                create = create or any(c in flags for c in "cruA")
                if "-" + flags[:1] in takes and len(flags) == 1:
                    expect = takes["-" + flags[:1]]
                    continue
                if "C" in flags and flags.index("C") < len(flags) - 1 and "f" not in flags[flags.index("C"):]:
                    dest = flags[flags.index("C") + 1:]
                elif flags.endswith("C"):
                    expect = "C"
                elif flags.endswith("T"):
                    expect = "list"
                elif "f" in flags:
                    expect = "f" if flags.endswith("f") else None
                    if not flags.endswith("f"):
                        archive = flags[flags.index("f") + 1:] or None
            else:
                mem.append(t)
    elif prog == "unzip":
        args = toks[1:]
        if any(t.startswith("-") and any(c in t[1:] for c in "lptvZz") and not t.startswith("--") for t in args):
            return 0
        extract = True
        junk = any(t.startswith("-") and "j" in t for t in args)
        i, excl = 0, False
        while i < len(args):
            t = args[i]
            if t == "-d" and i + 1 < len(args):
                dest = args[i + 1]
                i += 2
                continue
            if t.startswith("-d") and len(t) > 2:
                dest = t[2:]
            elif t in ("-x",):
                excl = True
            elif t == "-P" and i + 1 < len(args):
                i += 2
                continue
            elif not t.startswith("-") and not excl:
                if archive is None:
                    archive = t
                else:
                    mem.append(t)
            i += 1
        if junk:
            mem = [_pp.basename(m) for m in mem] or [_W]
    elif prog in ("7z", "7za", "7zr"):
        if len(toks) < 3:
            return 0
        if toks[1] in ("a", "u"):
            return named(next((t for t in toks[2:] if not t.startswith("-")), ""))
        if toks[1] not in ("x", "e"):
            return 0
        extract = True
        for t in toks[2:]:
            if t.startswith("-o"):
                dest = t[2:] or "."
            elif not t.startswith("-"):
                if archive is None:
                    archive = t
                else:
                    mem.append(t)
        if toks[1] == "e":
            mem = [_pp.basename(m) for m in mem] or [_W]
    elif prog == "zip":
        pos = [t for t in toks[1:] if not t.startswith("-")]
        if pos:
            a = pos[0]
            return named(a if _re.search(r"\.\w+$", _basename(a)) else a + ".zip")
        return 0
    else:                                              # python -m zipfile -e archive dest / -c archive files
        if "-c" in toks and toks.index("-c") + 1 < len(toks):
            return named(toks[toks.index("-c") + 1])
        i = toks.index("-e") if "-e" in toks else -1
        if i < 0 or i + 1 >= len(toks):
            return 0
        extract, archive = True, toks[i + 1]
        dest = toks[i + 2] if i + 2 < len(toks) else "."
    made = named(archive) if create and archive else 0
    if not extract or stdout:
        return made
    if unknown:
        mem = []
    if strip:
        mem = [_W + "/" + _pp.basename(m) for m in mem] if mem else []
    if not mem and members is not None and archive and not unknown:
        names = members(archive, cwd)
        if names is not None:
            mem = names if not strip else [_W + "/" + _pp.basename(m) for m in names]
            if not mem:
                return 0
    lv = made
    for m in mem or [_W]:
        lv = max(lv, named(_join([dest, _glob_shape(m) if m != _W else m]), listing=not mem))
    return lv


def _ev_level(ev, base, rel=None, members=None, resolve=None, nolink=False, syntax=False):
    """0 / 1 / 2 for one _ShWalk event (see _sh_level). code the walk could not see
    ("unknown": a script whose text is not known, code from stdin, a program in a variable) may write anything - 1, and 2
    when what is known of it (the texts earlier steps wrote into the script, the commands that changed it) names the file
    or lists files; nolink: a link the command makes is not a write (aliases of a material, _Trace.provenance).
    syntax: the step's output shows a SyntaxError - Python whose exact text does not
    compile (python3 - <<'EOF' / python3 -c "..." with a typo) ran nothing and writes nothing."""
    lv = 0
    if ev[0] == "unknown":
        hint = ev[2] if len(ev) > 2 else ""
        return 2 if hint and (_name_in(hint, base) or _MAY_NAME.search(hint)) else 1
    if ev[0] == "cmd":
        _, argv, outs, cwds, _pos = ev
        if nolink and argv and _sh_links(argv):
            return 0
        if nolink == "entry" and _entry_op(ev, rel):
            return 0                                     # (a link: removing / replacing it leaves the file as it was)
        for cwd in cwds:
            for op, fd, alts in outs:
                for x in alts:
                    lv = max(lv, _path_level(x, base, rel, cwd))
            if argv:
                for av in _sh_variants(argv):
                    lv = max(lv, _sh_writes_level(av, cwd, base, rel, members))
                    if lv == 2:
                        return 2
    elif ev[0] == "py":
        b = r"(?<![\w.\-])" + _re.escape(base) + _NAME_END
        _, codes, cwds, argv, env, _pos = ev
        for code in codes[:4]:
            if syntax and not _wild(code) and _compiles(code) is False:
                continue
            for cwd in cwds:
                for av in _sh_variants(list(argv), 6):
                    r = _py_scan(_code(code), base, rel, cwd, members, argv=tuple(av), environ=env, resolve=resolve,
                                 nolink=nolink)
                    lv = max(lv, (2 if _re.search(_PY_WRITE.format(b=b), code) else 0) if r is None else r)
                    if lv == 2:
                        return 2
    return lv


def _entry_op(ev, rel):
    """The walk event removes or replaces the directory entry `rel` itself: rm / unlink
    of it, mv onto it (a source in the same tree - /workspace or /tmp - so a rename, not a copy through the link) or away,
    ln -f onto it. rm / mv of a directory above it count too (rm without -r succeeds only on a file: then the link was
    not made inside it). Only exact paths and one known working directory."""
    if ev[0] != "cmd" or not ev[1] or len(ev[3]) != 1 or _wild(ev[3][0]) or any(len(w) != 1 for w in ev[1]):
        return False
    av = [w[0] for w in ev[1]]
    if not all(isinstance(a, str) and not _wild(a) for a in av):
        return False
    target = rel if rel.startswith("/") else "/workspace/" + rel
    path = lambda a: _norm(a if a.startswith("/") else ev[3][0].rstrip("/") + "/" + a)  # noqa: E731
    hit = lambda a: path(a) == target or target.startswith(path(a).rstrip("/") + "/")  # noqa: E731
    prog, args = _pp.basename(av[0]), av[1:]
    opts = "".join(a[1:] for a in args if a.startswith("-") and not a.startswith("--"))
    longs = [a for a in args if a.startswith("--")]
    pos = [a for a in args if not a.startswith("-")]
    if prog in ("rm", "unlink"):
        return any(hit(a) for a in pos)
    if prog == "mv" and len(pos) >= 2 and "t" not in opts and not set(opts) & set("niu") and \
            not any(a.split("=")[0] in ("--target-directory", "--no-clobber", "--interactive", "--update") for a in longs):
        # onto the link, or the link moved away (tradeoff: the link's new name is not followed as a link)
        root = lambda p: p.split("/")[1] if p.startswith("/") else ""  # noqa: E731
        return hit(pos[-1]) and all(root(path(a)) == root(target) for a in pos[:-1]) or \
            any(hit(a) for a in pos[:-1]) and root(path(pos[-1])) == root(target)
    if prog == "ln" and len(pos) >= 2 and ("f" in opts or "--force" in longs) and "t" not in opts:
        return path(pos[-1]) == target
    return False


def _py_entry_op(code, rel, cwd):
    """Python code removes or replaces the directory entry `rel` at its top level:
    os.remove / os.unlink(p), os.replace / os.rename(x, p) or (p, x), Path(p).unlink() with literal paths (p: rel or a
    directory above it - these calls fail on a non-empty directory, and the step ran without a traceback)."""
    try:
        tree = _ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return False
    target = rel if rel.startswith("/") else "/workspace/" + rel
    full = lambda v: _norm(v if v.startswith("/") else cwd.rstrip("/") + "/" + v)  # noqa: E731
    lit = lambda n: isinstance(n, _ast.Constant) and isinstance(n.value, str) and (   # (or a directory above it, as in _entry_op)
        full(n.value) == target or target.startswith(full(n.value).rstrip("/") + "/"))  # noqa: E731
    for st in tree.body:
        c = st.value if isinstance(st, _ast.Expr) and isinstance(st.value, _ast.Call) else None
        f = c.func if c is not None else None
        if not isinstance(f, _ast.Attribute) or c.keywords:
            continue
        if isinstance(f.value, _ast.Name) and f.value.id == "os" and (
                f.attr in ("remove", "unlink") and len(c.args) == 1 and lit(c.args[0]) or
                f.attr in ("replace", "rename") and len(c.args) == 2 and (lit(c.args[0]) or lit(c.args[1]))):
            return True
        if f.attr == "unlink" and isinstance(f.value, _ast.Call) and isinstance(f.value.func, _ast.Name) and \
                f.value.func.id == "Path" and len(f.value.args) == 1 and lit(f.value.args[0]):
            return True
    return False


def _sh_link_pairs(av):
    """(target, link) pairs of one ln / cp -l / cp -s command: `ln T`
    links ./<name>, `ln T... DIR` / -t DIR links DIR/<name>, `ln T L` links L (or L/<name> when L is a directory)."""
    args = [t for t in av[1:] if isinstance(t, str)]
    tdir, pos, skip = None, [], False
    for i, t in enumerate(args):
        if skip:
            skip = False
        elif t in ("-t", "--target-directory", "-S", "--suffix"):
            tdir, skip = (args[i + 1] if i + 1 < len(args) else None) if t in ("-t", "--target-directory") else tdir, True
        elif t.startswith("--target-directory="):
            tdir = t.split("=", 1)[1]
        elif not (t.startswith("-") and t != "-"):
            pos.append(t)
    if tdir:
        return [(p, tdir.rstrip("/") + "/" + _basename(p)) for p in pos]
    if len(pos) == 1:
        return [(pos[0], _basename(pos[0]))]
    return [(p, x) for p in pos[:-1] for x in (pos[-1], pos[-1].rstrip("/") + "/" + _basename(p))]


def _sh_links(argv):
    """ln / cp -l / cp -s: the command makes links."""
    prog = _pp.basename(_sh_single(argv[0]) or "")
    flags = [a for w in argv[1:] for a in w if isinstance(a, str) and a.startswith("-")]
    return prog in ("ln", "link") or prog == "cp" and any(f in ("--link", "--symbolic-link") or not f.startswith("--") and
                                                (("l" in f[1:]) or ("s" in f[1:])) for f in flags)


def _sh_level(walk, base, rel=None, members=None, resolve=None, nolink=False, syntax=False):
    """0 / 1 / 2 for a walked shell text: may it write the file named `base` (rel: its path under /workspace)? A write
    through an unknown part counts as naming the file when the text lists files (a glob, ls, find, xargs ...)."""
    lv = 0
    for i, ev in enumerate(walk.events):
        if nolink == "entry" and i in walk.uncond and _entry_op(ev, rel):
            break                                        # the link is gone: later writes to its path make a new file
        lv = max(lv, _ev_level(ev, base, rel, members, resolve, nolink, syntax))
        if lv == 2:
            return 2
    return 2 if lv == 1 and walk.lists else lv


def _shell_level(cmd, base, rel=None, cwd="/workspace", members=None, resolve=None):
    """Shell text: can it write the file named `base` (0 / 1 / 2 as in _path_level)?"""
    return _sh_level(_sh_walk(cmd, cwd, resolve), base, rel, members, resolve)


def _shell_rewrites(cmd, base, rel=None, cwd="/workspace"):
    return _shell_level(cmd, base, rel, cwd) > 0


# a Python script written by a heredoc in the same command (cat > x.py <<'EOF' ... EOF; python3 x.py)
_CAT_PY = _re.compile(r"\bcat\s*>\s*['\"]?[\w./-]+\.py['\"]?\s*<<-?\s*['\"]?(\w+)['\"]?[ \t]*\n(.*?)\n\s*\1\b", _re.S)


def _blank(cmd, rx, group):
    """cmd with the text of a regex group replaced by spaces (positions kept)."""
    return rx.sub(lambda m: m.group(0)[:m.start(group) - m.start()] + " " * (m.end(group) - m.start(group))
                  + m.group(0)[m.end(group) - m.start():], cmd)


def _workdir(step):
    a = _args(step)
    cwd = str(a.get("workdir") or "/workspace")
    cwd = _re.sub(r"^/tmp/teb-harness-cwd(?=/|$)", "/workspace", cwd)
    return _norm(cwd if cwd.startswith("/") else "/workspace/" + cwd)


def _rewrite_level(step, base, rel=None, members=None, resolve=None, walk=None, nolink=False):
    """0 / 1 / 2 (_path_level) for a python / shell step: may it write the file named `base` (rel: its path under
    /workspace)? Python that does not parse falls back to patterns (2 when they match). The step's args.workdir is its
    working directory. the python tool runs the code as /tmp/teb_X.py without
    arguments (sys.argv has one element); shell text is walked in execution order (_ShWalk); resolve(path) gives the
    text of scripts / modules earlier steps wrote; a write through an unknown part in code that lists files counts as 2."""
    a = _args(step)
    tool = step.get("tool")
    cwd = _workdir(step)
    b = r"(?<![\w.\-])" + _re.escape(base) + _NAME_END
    if tool == "python":
        code, out = str(a.get("code") or ""), str(step.get("output") or "")
        if _not_compiled(step):
            return 0                                     # the program did not compile: nothing ran
        code = _ran_part(code, out)
        r = _py_scan(code, base, rel, cwd, members, argv=_PYTOOL_ARGV, resolve=resolve, nolink=nolink)
        return (2 if _re.search(_PY_WRITE.format(b=b), code) else 0) if r is None else r
    if tool != "shell":
        return 0
    cmd = str(a.get("command") or "")
    w = walk if walk is not None else _sh_walk(cmd, cwd, resolve)
    syntax = _re.search(r"\n\s*(?:SyntaxError|IndentationError|TabError):", "\n" + str(step.get("output") or "")) is not None
    return _sh_level(w, base, rel, members, w.resolve_text, nolink, syntax)


def _ran_part(code, output):
    """The part of python tool code that ran: when the run ended with an uncaught
    exception whose outermost frame is the tool's script at line N, no top-level statement after the one holding line N
    ran (a loop or try holding it is kept whole)."""
    i = output.rfind("Traceback (most recent call last):")
    if i < 0:
        return code
    tail = output[i:]
    m = _re.match(r'Traceback \(most recent call last\):\s*\n\s*File "(?:/tmp/teb_[^"/]*\.py|<string>)", line (\d+), in <module>', tail)
    if not m or not _re.search(r"\n\w[\w.]*(?:Error|Exception|Exit|Interrupt|Warning)\b[^\n]*\s*(?:\(exit code [1-9]\d*\))?\s*$", tail):
        return code
    line = int(m.group(1))
    try:
        tree = _ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return code
    for st in tree.body:
        end = getattr(st, "end_lineno", None) or st.lineno
        if st.lineno <= line <= end:
            return "".join(code.splitlines(keepends=True)[:end])
    return code


def _rewrites(step, base, rel=None):
    """True if this step (not modelled as writing the file) may write a file of that name: the target of cp / mv /
    ImageMagick / tee / a redirection in shell text, or (Python, also inside heredocs / python -c) a write to a path that
    holds the name directly or through variables (_py_rewrites); Python that does not parse falls back to patterns.
    rel: the material's path under /workspace, so that a same-named file in another directory is another file."""
    return _rewrite_level(step, base, rel) > 0


def _conclusive(step, walk=None):
    """The syntax analysis of _rewrites saw all the code this step runs: Python that parses; shell text
    that parses, whose Python parses and that runs no script / sourced file / eval text it could not read.
    Then a write that the symbolic run could not name ("\\0any": a copy to a non-image path, a crash, a cwd-based path)
    does not count as a rewrite of a file that the analysis shows untouched. A write the analysis saw but could not
    resolve is reported by _rewrite_level as level 1 (2 when the code lists files)."""
    a = _args(step)
    tool = step.get("tool")
    if tool == "python":
        return _py_scan(str(a.get("code") or ""), "\0none\0") is not None or _not_compiled(step)
    if tool != "shell":
        return False
    w = walk if walk is not None else _sh_walk(str(a.get("command") or ""), _workdir(step))
    if not w.complete:
        return False
    # Python whose exact text does not parse, in a step whose output shows the SyntaxError, ran
    # nothing either (python3 - <<'EOF' with a typo)
    syntax = _re.search(r"\n\s*(?:SyntaxError|IndentationError|TabError):", str(step.get("output") or "")) is not None
    return all(_py_scan(_code(c), "\0none\0") is not None or syntax and not _wild(c)
               for ev in w.events if ev[0] == "py" for c in ev[1])


THRESH = 0.9           # zero-mean correlation a returned image must reach against the material region


def _decode(url):
    import base64
    import io
    from PIL import Image
    try:
        raw = base64.b64decode(url.split(",", 1)[1])
        im = Image.open(io.BytesIO(raw))
        im.load()
        return im.convert("L")
    except Exception:  # noqa: BLE001
        return None


def _source_gray(run, src):
    """The source as a grayscale PIL image and its scale (pixels per source unit): a material image, or a PDF page."""
    key = ("gray", src)
    if key in run._sizes:
        return run._sizes[key]
    out = None
    try:
        from PIL import Image
        if "#p" in src:
            rel, page = src.rsplit("#p", 1)
            root = (run.gold.parent / "materials").resolve() if run.gold else None
            f = (root / rel).resolve() if root and ".." not in rel.split("/") else None
            if f is not None and root in f.parents and f.is_file():
                import pypdfium2 as pdfium
                pdf = pdfium.PdfDocument(str(f))
                try:
                    pg = pdf[int(page) - 1]
                    out = (pg.render(scale=2).to_pil().convert("L"), 2.0)
                    pg.close()
                finally:
                    pdf.close()
        elif run.dicom and src in run.dicom_files():
            info = _dicom_parse(run.dicom_files()[src], pixels=True)
            if info is not None:
                import numpy as np
                a = info["array"]
                lo, hi = np.percentile(a, [0.5, 99.5])
                a = np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1) * 255
                out = (Image.fromarray(a.astype("uint8"), "L"), 1.0)
        elif run._material(src) is not None:
            with Image.open((run.gold.parent / "materials" / src).resolve()) as im:
                out = (im.convert("L"), 1.0)
    except Exception:  # noqa: BLE001
        out = None
    run._sizes[key] = out
    return out


def _ncc(a, b):
    import numpy as np
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    ma, mb, sa, sb = a.mean(), b.mean(), a.std(), b.std()
    if sa < 2 or sb < 2:                         # (nearly) flat: both must be flat and equally bright
        return 1.0 if sa < 2 and sb < 2 and abs(ma - mb) < 12 else 0.0
    a, b = a - ma, b - mb
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def _verify(img, url, run):
    """True if the image returned to the model matches the traced pieces of `img` (same aspect, correlated pixels)."""
    from PIL import Image
    att = _decode(url)
    if att is None or not isinstance(img, _Img) or not img.size or not img.pieces:
        return False
    W, H = att.size
    iw, ih = img.size
    if W < 8 or H < 8 or abs((W / H) / (iw / ih) - 1) > 0.04:
        return False
    sx, sy = W / iw, H / ih
    covered = 0.0
    for src, sbox, d in img.pieces:
        x0, y0, x1, y1 = max(0, d[0] * sx), max(0, d[1] * sy), min(W, d[2] * sx), min(H, d[3] * sy)
        if x1 - x0 < 8 or y1 - y0 < 8:
            continue
        got = _source_gray(run, src)
        if got is None:
            return False
        source, f = got
        box = (sbox[0] * f, sbox[1] * f, sbox[2] * f, sbox[3] * f)
        if box[2] - box[0] < 4 or box[3] - box[1] < 4 or box[2] > source.size[0] + 2 or box[3] > source.size[1] + 2:
            return False
        w = 48
        h = max(8, min(96, round(w * (y1 - y0) / (x1 - x0))))
        a = att.crop((round(x0), round(y0), round(x1), round(y1))).resize((w, h), Image.BILINEAR)
        b = source.crop(tuple(round(v) for v in box)).resize((w, h), Image.BILINEAR)
        if _ncc(a, b) < THRESH:
            return False
        covered += (x1 - x0) * (y1 - y0)
    return covered >= 0.5 * W * H


def _pieces(img):
    return [(src, tuple(round(v, 2) for v in s)) for src, s, d in img.pieces] if isinstance(img, _Img) and img.pieces else None


def _run_python(run, k, code, cwd, argv=None, here=None, noargs=False):
    it = _Interp(run, k, cwd, argv, here)
    it.noargs = noargs
    it.run_code(code)
    return it.writes


def _argv(cmd, m):
    """sys.argv of `python3 script.py args` (match m of _PYFILE) when the arguments are plain literals; else None."""
    rest = _re.split(r"&&|\|\||[;|\n>]", cmd[m.end():], maxsplit=1)[0]
    if any(c in rest for c in "$`*?<(){}"):
        return None
    try:
        return [m.group(1)] + _shlex.split(rest)
    except ValueError:
        return None


_HEREDOC = _re.compile(r"python3?\s+-\s*<<-?\s*['\"]?(\w+)['\"]?[ \t]*\n(.*?)\n\s*\1\b", _re.S)
_HEREDOC_BARE = _re.compile(r"python[\d.]*(?:\s+-)?\s*<<-?\s*['\"]?(\w+)['\"]?[ \t]*\n(.*?)\n\s*\1\b", _re.S)   # DICOM tasks
_CAT_HEREDOC = _re.compile(r"cat\s+>\s*(\S+)\s*<<-?\s*['\"]?(\w+)['\"]?[ \t]*\n(.*?)\n\s*\2\b", _re.S)
_PYC = _re.compile(r"python3?\s+-c\s+(\"(?:[^\"\\]|\\.){0,200000}\"|'[^']{0,200000}')", _re.S)
_PYFILE = _re.compile(r"python[\d.]*(?:\s+-[A-Za-z]+)*\s+((?:\S+/)?[\w.-]+\.py)\b")
_GEOMETRY_OPTS = {"-resize", "-scale", "-sample", "-rotate", "-gravity", "-extent", "-trim", "-thumbnail", "-geometry",
                  "-flip", "-flop", "-distort", "-shave", "-border", "-splice", "-chop", "-adaptive-resize", "-transpose",
                  "-transverse", "-roll", "-affine", "-transform", "-density", "-page", "-append", "+append", "-montage"}


def _shell_segments(cmd):
    return [seg for seg in _re.split(r"\s*(?:&&|\|\||;|\n)\s*", cmd) if seg.strip()][:200]


def _imagemagick(run, k, seg, cwd, out):
    try:
        toks = _shlex.split(seg)
    except ValueError:
        return
    if not toks or toks[0] not in ("convert", "magick"):
        return
    toks = toks[1:]
    toks = [t for t in toks if not _re.match(r"^\d*(?:&>>?|>>?&?|<|>\|)", t)]   # redirections (2>/dev/null)
    images = [t for t in toks if not t.startswith(("-", "+")) and _IMG.search(t)]
    if len(images) < 2:
        if images and toks and toks[-1] == images[-1]:
            out[_key(images[-1], cwd)] = None
        elif toks:
            # the output is not an image path ("$OUT", info:): not known; the one
            # image named is the input
            out["\0any"] = None
        return
    src, dst = images[0], images[-1]
    opts = [t for t in toks if t.startswith(("-", "+"))]
    crops = [i for i, t in enumerate(toks) if t == "-crop"]
    geom = None
    if len(crops) == 1 and crops[0] + 1 < len(toks):
        geom = _re.fullmatch(r"(\d+)x(\d+)\+(\d+)\+(\d+)", toks[crops[0] + 1])
    if geom is None or any(o in _GEOMETRY_OPTS for o in opts) or len(images) != 2:
        out[_key(dst, cwd)] = None
        return
    img = run.provenance(_key(src, cwd), k)
    w, h, x, y = (float(v) for v in geom.groups())
    out[_key(dst, cwd)] = img.crop((x, y, x + w, y + h)) if isinstance(img, _Img) else None


_FAILED = _re.compile(r"Traceback \(most recent call last\)|\(exit code [1-9]\d*\)|exit code: [1-9]")


def _step_writes(run, k):
    s = run.steps[k]
    if _not_compiled(s):
        return {}                                      # nothing ran
    out = _step_writes_raw(run, k)
    if s.get("tool") in ("python", "shell") and (_FAILED.search(str(s.get("output") or "")) or not _ok(s)):
        # the code stopped somewhere: files it would write may or may not have been written
        out = {p: None for p in out}
        out["\0any"] = None
    return out


def _step_writes_raw(run, k):
    s = run.steps[k]
    tool, a = s.get("tool"), _args(s)
    cwd = a.get("workdir") or "/workspace"
    if tool == "python":
        # top-level statements after the one that raised did not run
        return _run_python(run, k, _ran_part(str(a.get("code") or ""), str(s.get("output") or "")), cwd, noargs=True)
    if tool == "shell":
        cmd = str(a.get("command") or "")[:400_000]
        w = run.walk(k)
        cwd0 = _workdir(s)

        def cwd_at(pos):
            # the working directory the shell walk found for the command at this
            # position (cd / pushd on any line, && chains; a conditional cd leaves it unknown)
            c = w.cwd_at(pos) if w is not None else None
            return cwd0 if c is None else c

        def body(pos, raw):
            """The text Python got from the shell (variables and loop items expanded); None if it is not known."""
            ev = w.py_at(pos) if w is not None else None
            if ev is None or len(ev[1]) != 1:
                return raw if ev is None else None
            return None if _wild(ev[1][0]) else ev[1][0]
        out = {}
        here = {}
        if run.dicom:
            for m in _CAT_HEREDOC.finditer(cmd):
                here.setdefault(_key(m.group(1), cwd_at(m.start())), (m.start(), m.group(3)))
        before = lambda pos: {r: t for r, (st, t) in here.items() if st < pos}   # heredocs written earlier in the command
        bodies = [(m.start(), m.group(2)) for m in (_HEREDOC_BARE if run.dicom else _HEREDOC).finditer(cmd)]
        for m in _PYC.finditer(cmd):
            raw = m.group(1)[1:-1]
            bodies.append((m.start(), raw.replace('\\"', '"') if m.group(1).startswith('"') else raw))
        for pos, raw in bodies:
            code, c = body(pos, raw), cwd_at(pos)
            if code is None or _W in c:
                out["\0any"] = None                    # Python whose text or directory is not known
                continue
            out.update(_run_python(run, k, code, c, here=before(pos)))
        for m in _PYFILE.finditer(cmd):
            c = cwd_at(m.start())
            if _W in c:
                out["\0any"] = None
                continue
            rel = _key(m.group(1), c)
            code = here[rel][1] if rel in here and here[rel][0] < m.start() else run.script(rel, k)
            if code:
                out.update(_run_python(run, k, code, c, argv=_argv(cmd, m) if run.dicom else None,
                                       here=before(m.start())))
            elif code is None and run.script(rel, k, expanded=True) is None and run.script_hint(rel, k):
                out["\0any"] = None                    # a script the run wrote, its text not known
        stripped = cmd
        for x, y in sorted(w.heredocs if w is not None else (), reverse=True):   # heredoc bodies are not commands
            stripped = stripped[:x] + _re.sub(r"[^\n]", " ", stripped[x:y]) + stripped[y:]
        at = 0
        for seg in _shell_segments(stripped):
            head = seg.split()[0] if seg.split() else ""
            i = stripped.find(seg, at)
            at = i + len(seg) if i >= 0 else at
            if head == "magick" and seg.split()[1:2] in (["mogrify"], ["identify"]):
                seg = seg.split(None, 1)[1]            # ImageMagick 7 subcommands
                head = seg.split()[0]
            if head in ("convert", "magick", "cp", "mv", "mogrify") and i >= 0 and w is not None and w.complete and \
                    not any(a <= i <= b for a, b, _ in w.cwds):
                continue                               # a command the walk never ran
            cwd = cwd_at(i if i >= 0 else at)
            if _W in cwd:
                if head in ("convert", "magick", "cp", "mv", "mogrify"):
                    out["\0any"] = None
                continue
            if head in ("convert", "magick"):
                _imagemagick(run, k, seg, cwd, out)
            elif head in ("cp", "mv"):
                try:
                    raw = _shlex.split(seg)[1:]
                except ValueError:
                    raw = []
                toks = [t for t in raw if not t.startswith("-")]
                if "-t" in raw[:-1]:                   # cp -t DIR src: DIR/<src name>
                    tdir = raw[raw.index("-t") + 1]
                    toks.remove(tdir)
                    toks = [toks[0], _pp.join(tdir, _pp.basename(toks[0]))] if len(toks) == 1 else toks + [""]
                if len(toks) == 2 and _IMG.search(toks[1]):
                    src = run.provenance(_key(toks[0], cwd), k)
                    out[_key(toks[1], cwd)] = src.copy() if isinstance(src, _Img) else None
                elif toks:
                    out["\0any"] = None
            elif head == "mogrify":
                toks = seg.split()
                fmt = toks[toks.index("-format") + 1] if "-format" in toks[:-1] else None
                odir = toks[toks.index("-path") + 1] if "-path" in toks[:-1] else None
                for t in toks[1:]:
                    if _IMG.search(t) and t not in (fmt, odir):
                        # -format jpg writes map.jpg, -path dir writes dir/map.png; otherwise in place
                        t2 = _pp.splitext(t)[0] + "." + fmt.strip("'\"") if fmt else t
                        out[_key(_pp.join(odir.strip("'\""), _pp.basename(t2)) if odir else t2, cwd)] = None
        return out
    if tool == "zoom":
        o = _out_json(s)
        dst = o.get("saved_to")
        if not dst:
            return {}
        src = run.provenance(_key(a.get("path")), k)
        if not isinstance(src, _Img) or not o.get("bbox"):
            return {_key(dst): None}
        try:
            img = src.crop(tuple(float(v) for v in o["bbox"]))
            if img is not U and o.get("output_size"):
                img = img.resize(o["output_size"])
        except (TypeError, ValueError):
            img = None
        return {_key(dst): img if isinstance(img, _Img) else None}
    if tool == "document" and a.get("op") == "render_page":
        o = _out_json(s)
        dst = o.get("saved_to")
        if not dst:
            return {}
        try:
            page, dpi = int(o.get("page", a.get("page", 1))), float(o.get("dpi") or a.get("dpi") or 72)
            full = o.get("rendered_size")
            pw, ph = float(full[0]), float(full[1])
        except (TypeError, ValueError, IndexError):
            return {_key(dst): None}
        f = 72.0 / dpi
        src = f"{_key(a.get('path'))}#p{page}"
        run._sizes[("page", src)] = pw * f * ph * f
        page_img = _Img([(src, (0, 0, pw * f, ph * f), (0, 0, pw, ph))], (pw, ph))
        bbox = o.get("bbox")
        if bbox:
            try:
                page_img = page_img.crop(tuple(float(v) for v in bbox))
            except (TypeError, ValueError):
                return {_key(dst): None}
        return {_key(dst): page_img if isinstance(page_img, _Img) else None}
    if tool in ("write", "edit") and _IMG.search(str(a.get("path") or a.get("file_path") or "")):
        return {_key(a.get("path") or a.get("file_path")): None}
    if tool not in VIEW_TOOLS and tool not in ("write", "edit"):
        # any other tool that reports a file it saved (hash_codec save_to ...) wrote it
        dst = _out_json(s).get("saved_to")
        if isinstance(dst, str) and dst.strip():
            return {_key(dst): None}
    return {}


def _bbox_arg(a, img):
    """A zoom / ocr bbox in the viewed image's pixels (None = whole image, False = unusable)."""
    b = a.get("bbox")
    if b is None or b == "" or b == []:
        return None
    if isinstance(b, str):
        try:
            b = _json.loads(b)
        except ValueError:
            return False
    try:
        b = [float(x) for x in b]
    except (TypeError, ValueError):
        return False
    if len(b) != 4:
        return False
    if a.get("normalized") in (True, "true", "True"):
        if not img.size:
            return False
        b = [b[0] * img.size[0], b[1] * img.size[1], b[2] * img.size[0], b[3] * img.size[1]]
    return b


def _tracer(state):
    hist = list(getattr(state, "history", None) or [])
    cache = getattr(state, "cache", None)
    gold = getattr(state, "gold_dir", None)
    if cache is None:
        return _Trace(hist, gold), len(hist)
    run = cache.get("provenance._Trace")
    if run is None or run.gold != (_Path(gold) if gold else None) or any(a is not b for a, b in zip(run.steps, hist)):
        run = cache["provenance._Trace"] = _Trace(hist, gold)
    elif len(run.steps) < len(hist):
        run.steps.extend(hist[len(run.steps):])   # the labeller only ever appends steps; earlier writes stay valid
    return run, len(hist)


def _index(step, state, run, n):
    """Position of `step` in the run (history ends with the current step); n if it is not part of it."""
    if n and run.steps[n - 1] is step:
        return n - 1
    for i in range(n - 1, -1, -1):
        if run.steps[i] is step or (step.get("step") is not None and run.steps[i].get("step") == step.get("step")
                                    and run.steps[i].get("tool") == step.get("tool")):
            return i
    return n


def image_origin(path, state, step=None):
    run, n = _tracer(state)
    k = _index(step, state, run, n) if step is not None else n
    return _pieces(run.provenance(_key(path), k))


def written_images(step, state):
    run, n = _tracer(state)
    k = _index(step, state, run, n)
    if k >= len(run.steps):          # a step outside the history (unit tests): trace it on its own
        run = _Trace(run.steps + [step], run.gold)
        k = len(run.steps) - 1
    return {p: _pieces(img) for p, img in run.writes(k).items() if not p.startswith("\0")}


def trace(step, state, verify=True):
    """verify: confirm a solver-made image against the pixels the step returned (see the module docstring); a direct
    view of a task material needs no confirmation (its geometry comes from the call itself)."""
    if step.get("tool") not in VIEW_TOOLS or not _ok(step):
        return None
    a = _args(step)
    run, n = _tracer(state)
    k = _index(step, state, run, n)
    rel = _key(a.get("path") or a.get("file_path"))
    img = run.provenance(rel, k)
    if not isinstance(img, _Img):
        return None
    if step.get("tool") in ("zoom", "ocr"):
        b = _bbox_arg(a, img)
        if b is False:
            return None
        if b is not None:
            img = img.crop(b)
            if img is U:
                return None
    # a material that a step wrote back (ImageOps.invert(im).save("map.png"): same
    # geometry, other pixels) is solver-made content, not a direct view - its returned pixels must confirm it
    direct = len(img.pieces) == 1 and img.pieces[0][0] == rel and not run.written(rel, k)
    if verify:
        shown = [u for u in step.get("images") or [] if str(u).startswith("data:image")]   # server logs keep paths
        if not direct and (not shown or not _verify(img, shown[0], run)):
            return None
    return _pieces(img)


def _area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _source_area(source, state):
    run, _ = _tracer(state)
    if "#p" in source:
        run.writes(len(run.steps) - 1) if run.steps else None
        return run.page_area(source)
    m = run._material(source) or (run._dicom(source) if run.dicom else None)
    return m.size[0] * m.size[1] if m is not None and m.size else None


IMAGELESS_OCR_VIEWS = True


def _imageless_ocr(step):
    return step.get("tool") == "ocr" and not any(step.get("images") or [])


def shows(step, state, source, point=None, box=None, min_cover=0.5, max_share=None, verify=True):
    if not IMAGELESS_OCR_VIEWS and _imageless_ocr(step):
        return False
    pieces = trace(step, state, verify=verify)
    if not pieces:
        return False
    total = None
    if max_share is not None:
        total = _source_area(source, state)
        if not total:
            return False
    for src, b in pieces:
        if src != source:
            continue
        if max_share is not None and _area(b) > max_share * total:
            continue
        if point is not None and b[0] <= point[0] <= b[2] and b[1] <= point[1] <= b[3]:
            return True
        if box is not None:
            inter = (max(b[0], box[0]), max(b[1], box[1]), min(b[2], box[2]), min(b[3], box[3]))
            if _area(box) and _area(inter) / _area(box) >= min_cover:
                return True
        if point is None and box is None:
            return True
    return False
