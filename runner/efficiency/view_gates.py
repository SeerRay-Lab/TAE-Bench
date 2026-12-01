"""Central gates on what a view step showed.

A view must show the expected material. The path and file name alone do not establish its identity.

overwritten  a view of an image / PDF task material (by its workspace path) after an earlier step changed or deleted
               that file (the run's snapshot manifests list it and the stored copy differs from materials/; without
               snapshots: a write the provenance trace modelled) shows the solver's file, not the material: the step
               satisfies no node, unless the view still shows THAT material (Gates.attributed): provenance.trace
               attributes it to pieces of the material at the viewed path only (a modelled, pixel-verified rewrite such
               as a crop or rotation saved in place), or the stored file holds the material's pixels re-saved, turned by
               a multiple of 90 degrees or mirrored (mogrify -rotate 180 in place, which the trace does not model; turned
               or mirrored: only for a view of the whole image).
  blank        a step whose returned images are all uniform (grayscale std < 0.5; a faint watermark, std ~ 1, is not)
               showed nothing: it satisfies no rule_check node.
               answer_match nodes are unaffected (they match the step's text, not its pixels).

REST runs (steps.jsonl without a session export) record returned images as server paths; convert_server_images
turns them into data: URLs from the per-step snapshot copy of the file (or the task material, or the run's final/
copy), scaled as the server sent it (the size the zoom / document output reports, else down to a longest side of 1568
px), so that blank detection, provenance checks, and size checks use the rendered view.
"""
import base64
import io
import posixpath
import re
from pathlib import Path

_IMG = re.compile(r"\.(?:png|jpe?g|webp|bmp|tiff?|gif)$", re.I)
_DOC = re.compile(r"\.(?:pdf)$", re.I)
_SERVER = (re.compile(r"^/workspace/runs/[^/]+/fs/workspace/(.+)$"), re.compile(r"^/workspace/(.+)$"))
PATH_KEYS = ("path", "file_path", "file", "image", "image_path", "pdf", "pdf_path")
CODE_TOOLS = frozenset({"python", "shell", "bash", "write", "edit", "glob", "grep", "calculator", "submit_answer"})


def _rel(p, cwd="/workspace"):
    p = str(p or "").strip().strip("'\"")
    if not p:
        return ""
    p = re.sub(r"^/tmp/teb-harness-cwd/", "/workspace/", p)
    full = posixpath.normpath(p if p.startswith("/") else posixpath.join(cwd, p))
    return full[len("/workspace/"):] if full.startswith("/workspace/") else full


def _target(step):
    a = step.get("args")
    if not isinstance(a, dict) or step.get("tool") in CODE_TOOLS:
        return ""
    for k in PATH_KEYS:
        if isinstance(a.get(k), str) and a.get(k).strip():
            return _rel(a[k])
    return ""


def _mime(path):
    ext = Path(path).suffix.lower().lstrip(".") or "png"
    return "jpeg" if ext in ("jpg", "jpeg") else ext


def convert_server_images(steps, run_dir, snapshots, task_dir, state_cls):
    """In place: server-path images of steps.jsonl steps -> data: URLs (the file as it was after that step)."""
    run_dir = Path(run_dir)
    mat = Path(task_dir) / "materials" if task_dir else None
    for s in steps:
        imgs = s.get("images")
        if not imgs or not isinstance(imgs, list) or s.get("step") is None:
            continue                     # (some logs record a count here instead of a list)
        out = []
        for u in imgs:
            u = str(u)
            if u.startswith("data:"):
                out.append(u)
                continue
            rel = None
            for rx in _SERVER:
                m = rx.match(u)
                if m:
                    rel = m.group(1)
                    break
            f = None
            if rel and snapshots is not None:
                try:
                    f = state_cls(snapshots, s["step"], None).path(rel)
                except Exception:  # noqa: BLE001
                    f = None
            if f is None and rel and mat is not None and (mat / rel).is_file() and ".." not in rel.split("/"):
                f = mat / rel
            if f is None and rel and (run_dir / "final" / rel).is_file() and ".." not in rel.split("/"):
                f = run_dir / "final" / rel
            if f is not None:
                try:
                    out.append(_as_sent(f, _sent_size(s, len(out))))
                    continue
                except OSError:
                    pass
            out.append(u)
        s["images"] = out


SERVER_MAX_SIDE = 1568   # the tool server scales a returned image down to this longest side before sending it


def _sent_size(step, i):
    """returned_images[i].sent_size from a zoom / document JSON output (None if the output does not say)."""
    import json
    raw = str(step.get("output") or "")
    j = raw.find("{")
    if j < 0 or "returned_images" not in raw:
        return None
    try:
        o, _ = json.JSONDecoder().raw_decode(raw[j:])
        sz = o["returned_images"][i]["sent_size"]
        return (int(round(float(sz[0]))), int(round(float(sz[1]))))
    except Exception:  # noqa: BLE001
        return None


def _as_sent(f, sent=None):
    """data: URL of image file f as the model received it: scaled to the size the tool reported as sent, else down to the
    server's longest side (rules read the returned size, e.g. to decide whether labels were legible)."""
    raw = f.read_bytes()
    try:
        from PIL import Image
        with Image.open(io.BytesIO(raw)) as im:
            w, h = im.size
            if sent is None and max(w, h) > SERVER_MAX_SIDE:
                k = SERVER_MAX_SIDE / float(max(w, h))
                sent = (max(1, int(round(w * k))), max(1, int(round(h * k))))
            if sent and tuple(sent) != (w, h):
                im2 = im.convert("RGB").resize(tuple(sent), Image.LANCZOS)
                buf = io.BytesIO()
                im2.save(buf, format="PNG")
                return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    except Exception:  # noqa: BLE001 - not decodable here: pass the bytes on unchanged
        pass
    return f"data:image/{_mime(f.name)};base64," + base64.b64encode(raw).decode()


def material_copy(rel, mats=None, mat_dir=None, state=None):
    """True if the workspace file `rel`, as it was after the
    current step, is a byte-identical copy of a task material - of one of `mats` (paths under mat_dir), or of any material
    with the same file name (mats None). For rule helpers that identify a material view by its exact workspace path
: cp maps/*.png work/ and a view of work/x.png shows the material itself.
    state: the rule's State (default: evidence.current_rule_state()); runs without snapshots: False."""
    if not rel or rel.startswith("/") or ".." in rel.split("/") or mat_dir is None:
        return False
    if state is None:
        try:
            import evidence
            state = evidence.current_rule_state()
        except Exception:  # noqa: BLE001
            state = None
    if state is None or getattr(state, "snapshots", None) is None:
        return False
    try:
        cur = state.path(rel)
    except Exception:  # noqa: BLE001
        cur = None
    if cur is None:
        return False
    mat_dir = Path(mat_dir)
    if mats is None:
        mats = [q.relative_to(mat_dir).as_posix() for q in mat_dir.rglob(Path(rel).name) if q.is_file()]
    try:
        size = cur.stat().st_size
        raw = None
        for m in mats:
            q = mat_dir / m
            if q.is_file() and q.stat().st_size == size:
                raw = cur.read_bytes() if raw is None else raw
                if q.read_bytes() == raw:
                    return True
    except OSError:
        return False
    return False


def blank_image(url):
    """True if a data: URL image is (almost) uniform."""
    try:
        from PIL import Image
        raw = base64.b64decode(url.split(",", 1)[1])
        im = Image.open(io.BytesIO(raw))
        im.load()
    except Exception:  # noqa: BLE001
        return False
    return _uniform(im)


def _uniform(im):
    try:
        import numpy as np
        g = im.convert("L")
        g.thumbnail((512, 512))
        a = np.asarray(g, dtype=float)
    except Exception:  # noqa: BLE001
        return False
    if a.size == 0:
        return False
    # (essentially) one grey level: a white / black canvas (grayscale std < 0.5: any mark of 20 grey levels covering more
    # than 0.06 % of the pixels raises it above). Not "low contrast": faint content such as a watermark micro-token in a
    # screenshot footer (std 0.93) is what such a view is for
    return float(a.std()) < 0.5


class Gates:
    """Per run: decides, step by step, whether a view showed an overwritten material or a blank image."""

    def __init__(self, task_dir, snapshots, steps):
        self.task_dir = Path(task_dir) if task_dir else None
        self.mat = self.task_dir / "materials" if self.task_dir else None
        self.snapshots = snapshots
        self.steps = steps
        self._changed = None
        self._blank = {}

    def _material(self, rel):
        if not rel or rel.startswith("/") or ".." in rel.split("/") or self.mat is None:
            return None
        f = self.mat / rel
        return f if f.is_file() and (_IMG.search(rel) or _DOC.search(rel)) else None

    def _changed_by(self):
        """{workspace-relative path: [step numbers whose snapshot manifest lists it as changed / deleted]} (step 0 = the
        initial state, not counted)."""
        if self._changed is None:
            self._changed = {}
            if self.snapshots is not None:
                import json
                for d in self.snapshots.glob("step_*"):
                    tail = d.name[5:]
                    if not tail.isdigit() or int(tail) == 0:
                        continue
                    try:
                        man = json.loads((d / "_manifest.json").read_text())
                    except (OSError, ValueError):
                        continue
                    for p in (man.get("changed") or []) + (man.get("deleted") or []) + (man.get("too_large") or []):
                        self._changed.setdefault(_rel(p if str(p).startswith("/") else "/workspace/" + str(p)),
                                                 []).append(int(tail))
        return self._changed

    def overwritten(self, step, state, trace_state=None):
        """The step views an image / PDF task material that an earlier step changed (see the module docstring)."""
        rel = _target(step)
        f = self._material(rel)
        if f is None or step.get("step") is None:
            return False
        k = step["step"]
        if self.snapshots is not None:
            hits = [j for j in self._changed_by().get(rel, []) if j < k or (j == k and step.get("tool") in CODE_TOOLS)]
            if not hits:
                return False
            try:
                cur = state.path(rel)
            except Exception:  # noqa: BLE001
                cur = None
            if cur is None:
                return True                      # deleted (or too large to keep): not the material any more
            try:
                return cur.read_bytes() != f.read_bytes()
            except OSError:
                return True
        # no snapshots: only a write the provenance trace modelled counts (an unmodelled possible write is not proof)
        if not _IMG.search(rel) or trace_state is None:
            return False
        try:
            import provenance
            run, n = provenance._tracer(trace_state)
            i = provenance._index(step, trace_state, run, n)
            return bool(run.written(rel, i))
        except Exception:  # noqa: BLE001
            return False

    def attributed(self, step, pieces, state=None):
        """An overwritten material's view still shows that material (module docstring): pieces = provenance.trace(step,
        state)."""
        rel = _target(step)
        if pieces:
            return {str(src).split("#", 1)[0] for src, _ in pieces} == {rel}
        return self._same_pixels(step, rel, state)

    def _same_pixels(self, step, rel, state):
        f = self._material(rel)
        if f is None or not _IMG.search(rel) or self.snapshots is None or state is None:
            return False
        try:
            cur = state.path(rel)
        except Exception:  # noqa: BLE001
            cur = None
        if cur is None:
            return False
        try:
            import numpy as np
            from PIL import Image, ImageOps
            with Image.open(f) as m0, Image.open(cur) as c0:
                m, c = m0.convert("RGB"), c0.convert("RGB")
            ops = [lambda i: i, lambda i: i.transpose(Image.Transpose.ROTATE_180), ImageOps.mirror, ImageOps.flip,
                   lambda i: i.transpose(Image.Transpose.ROTATE_90), lambda i: i.transpose(Image.Transpose.ROTATE_270),
                   lambda i: i.transpose(Image.Transpose.TRANSPOSE), lambda i: i.transpose(Image.Transpose.TRANSVERSE)]
            small_c = np.asarray(c.resize((128, 128)), dtype=float)
            for n, op in enumerate(ops):
                t_ = op(m)
                if t_.size != c.size:
                    continue
                if float(np.abs(np.asarray(t_.resize((128, 128)), dtype=float) - small_c).mean()) < 4.0:
                    return n == 0 or self._whole_view(step, c.size)
        except Exception:  # noqa: BLE001
            return False
        return False

    @staticmethod
    def _whole_view(step, size):
        """A read, or a zoom / ocr whose box covers (almost) the whole image."""
        if step.get("tool") == "read":
            return True
        a = step.get("args") or {}
        b = a.get("bbox")
        if not b:
            return True
        try:
            if isinstance(b, str):
                import json
                b = json.loads(b)
            b = [float(x) for x in b]
            if a.get("normalized") in (True, "true", "True"):
                b = [b[0] * size[0], b[1] * size[1], b[2] * size[0], b[3] * size[1]]
            w = max(0.0, min(size[0], b[2]) - max(0.0, b[0]))
            h = max(0.0, min(size[1], b[3]) - max(0.0, b[1]))
            return w * h >= 0.95 * size[0] * size[1]
        except Exception:  # noqa: BLE001
            return False

    def blank(self, step, state=None):
        """Every image the step returned is (almost) uniform (False when it returned none we can decode), or the step is
        a read / zoom / ocr of an image file whose viewed region is (almost) uniform - the zoom tool draws its grid and
        labels over the region, so a blank region does not return a uniform image."""
        key = id(step)
        hit = self._blank.get(key)
        if hit is not None and hit[0] is step:
            return hit[1]
        imgs = step.get("images") if isinstance(step.get("images"), list) else []
        urls = [u for u in imgs if str(u).startswith("data:image")]
        res = bool(urls) and len(urls) == len(imgs) and all(blank_image(u) for u in urls)
        if not res and step.get("tool") in ("read", "zoom", "ocr") and step.get("ok") is not False:
            res = self._region_blank(step, state)
        self._blank[key] = (step, res)
        return res

    def _file_at(self, rel, state):
        """The file at workspace path rel as it was after the current step (snapshot copy, task material, final/ copy)."""
        if not rel or ".." in rel.split("/"):
            return None
        if self.snapshots is not None and state is not None:
            try:
                f = state.path(rel)
            except Exception:  # noqa: BLE001
                f = None
            if f is not None:
                return f
            if rel in self._changed_by():
                return None                      # changed / deleted, and no copy kept: unknown
        if self.mat is not None and (self.mat / rel).is_file():
            return self.mat / rel
        return None

    def _region_blank(self, step, state):
        rel = _target(step)
        if not rel or not _IMG.search(rel):
            return False
        f = self._file_at(rel, state)
        if f is None:
            return False
        try:
            from PIL import Image
            with Image.open(f) as im:
                im.load()
                a = step.get("args") or {}
                b = a.get("bbox") if step.get("tool") != "read" else None
                if b:
                    if isinstance(b, str):
                        import json
                        b = json.loads(b)
                    b = [float(x) for x in b]
                    if len(b) != 4:
                        return False
                    if a.get("normalized") in (True, "true", "True"):
                        b = [b[0] * im.size[0], b[1] * im.size[1], b[2] * im.size[0], b[3] * im.size[1]]
                    b = [max(0, min(im.size[0], b[0])), max(0, min(im.size[1], b[1])),
                         max(0, min(im.size[0], b[2])), max(0, min(im.size[1], b[3]))]
                    if b[2] - b[0] < 1 or b[3] - b[1] < 1:
                        return False
                    im = im.crop(tuple(round(v) for v in b))
                return _uniform(im)
        except Exception:  # noqa: BLE001
            return False
