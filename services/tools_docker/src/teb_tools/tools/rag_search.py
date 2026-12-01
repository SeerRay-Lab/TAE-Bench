"""Hybrid retrieval over a workspace corpus: BM25 (jieba + Latin tokens) and bge-m3 dense vectors, fused by RRF."""

import functools
import hashlib
import io
import json
import math
import os
import threading
from collections import Counter
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import regex
from pydantic import Field

from teb_tools.core import config
from teb_tools.core.errors import require
from teb_tools.core.models import MODEL_REPOS, ModelSlot, manifest, pick_device, snapshot_path
from teb_tools.core.registry import tool
from teb_tools.core.workspace import relative, resolve_path

SUPPORTED = {".txt", ".md", ".html", ".htm", ".json", ".csv", ".pdf", ".docx", ".pptx", ".doc", ".odt", ".ppt"}
MAX_FILES = 2000
MAX_CORPUS_BYTES = 500_000_000
_TOKEN = regex.compile(r"\p{Han}+|[\p{L}\p{N}]+")
_index_lock = threading.Lock()  # guards _fingerprint_locks
_fingerprint_locks: dict[str, threading.Lock] = {}


def _load_embedder():
    import torch
    from sentence_transformers import SentenceTransformer

    device = pick_device(3000)
    model = SentenceTransformer(str(snapshot_path(MODEL_REPOS["rag_search"])), device=device,
                                model_kwargs={"dtype": torch.float16 if device.startswith("cuda") else torch.float32})
    return model, device


EMBEDDER = ModelSlot(_load_embedder, name="rag_search", backend="torch",
                    describe=lambda value: {"device": value[1]})


_STOPWORDS = frozenset("""
a an and are as at be been but by can could did do does for from had has have how i in into is it its of on or
such than that the their them then there these they this to was were what when where which who whom why will
with would you your 的 了 是 在 和 与 及 或 有 为 对 等 也 就 都 而 被 把
""".split())


def _tokens(text: str) -> list[str]:
    import jieba

    out = []
    for piece in _TOKEN.findall(text.lower()):
        if regex.match(r"\p{Han}", piece):
            out.extend(t for t in jieba.lcut(piece) if t.strip() and t not in _STOPWORDS)
        elif piece not in _STOPWORDS:
            out.append(piece)
    return out


def _extract(path: Path) -> list[tuple[int | None, str]]:
    """(page, text) units; page is None for unpaged files."""
    suffix = path.suffix.lower()
    if suffix in {".pdf", ".docx", ".pptx", ".doc", ".odt", ".ppt"}:
        from teb_tools.tools.document import PDFIUM_LOCK, _open_pdf, _page_text, _pdf_for

        with PDFIUM_LOCK:  # pdfium is not thread-safe
            pdf_path, _ = _pdf_for(path)
            pdf = _open_pdf(pdf_path)
            units = [(i + 1, _page_text(pdf, i)) for i in range(len(pdf))]
            pdf.close()
        return units
    raw = path.read_bytes()
    for encoding in ("utf-8", "gb18030"):
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        text = raw.decode("utf-8", errors="replace")
    if suffix in {".html", ".htm"}:
        import trafilatura

        text = trafilatura.extract(text, include_tables=True) or ""
    return [(None, text)]


def _chunks(text: str, size: int, overlap: int) -> list[tuple[int, int]]:
    spans, start = [], 0
    while start < len(text):
        end = min(len(text), start + size)
        if end < len(text):
            # Prefer to cut at a paragraph or sentence boundary in the last 25% of the window.
            window = text[start + size * 3 // 4:end]
            cut = max(window.rfind("\n\n"), window.rfind("\n"), window.rfind("。"), window.rfind(". "))
            if cut != -1:
                end = start + size * 3 // 4 + cut + 1
        spans.append((start, end))
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return spans


def _collect(corpus: str, pattern: str) -> list[Path]:
    root = resolve_path(corpus, must_exist=False)
    if root.is_file():
        return [root]
    require(root.is_dir(), f"corpus not found: {corpus}")
    files = sorted(p for p in root.glob(pattern) if p.is_file() and p.suffix.lower() in SUPPORTED
                   and config.OUTPUT_SUBDIR not in p.relative_to(root).parts)
    require(files, f"no supported files under {corpus} matching {pattern}")
    require(len(files) <= MAX_FILES, f"corpus has more than {MAX_FILES} files")
    require(sum(p.stat().st_size for p in files) <= MAX_CORPUS_BYTES, "corpus larger than 500 MB")
    return files


@functools.lru_cache(maxsize=65536)
def _digest(path: str, size: int, mtime_ns: int) -> str:
    """sha256 of a file's bytes; memoised per (path, size, mtime) so a corpus is hashed once per sandbox copy."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _atomic_write(path: Path, data: bytes) -> None:
    """Write via a per-writer temp file + rename: server replicas share /cache, and a reader in another process must
    never see a half-written index (the in-process fingerprint lock does not cover other processes)."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _lock_for(fingerprint: str) -> threading.Lock:
    with _index_lock:
        return _fingerprint_locks.setdefault(fingerprint, threading.Lock())


def _build_index(files: list[Path], chunk_chars: int, overlap: int, dense: bool) -> tuple[Path, dict]:
    # Keyed by content, not mtime: every sandbox gets a fresh copy of the same corpus (new mtimes), and an
    # mtime key made each run re-embed it while holding the lock that every other rag_search call waits on.
    stats = [(p, p.stat()) for p in files]
    fingerprint = hashlib.sha256(json.dumps(
        [[relative(p), st.st_size, _digest(str(p), st.st_size, st.st_mtime_ns)] for p, st in stats]
        + [chunk_chars, overlap, manifest().get(MODEL_REPOS["rag_search"], {}).get("revision")]).encode()).hexdigest()[:24]
    index_dir = config.CACHE_DIR / "rag" / fingerprint
    meta_path = index_dir / "chunks.json"
    with _lock_for(fingerprint):  # one build per corpus; different corpora do not wait on each other
        if not meta_path.exists():
            chunks = []
            for path in files:
                for page, text in _extract(path):
                    for start, end in _chunks(text, chunk_chars, overlap):
                        body = text[start:end].strip()
                        if body:
                            chunks.append({"id": len(chunks), "file": relative(path), "page": page,
                                           "char_start": start, "char_end": end, "text": body})
            require(chunks, "corpus contains no extractable text")
            index_dir.mkdir(parents=True, exist_ok=True)
            _atomic_write(meta_path, json.dumps({"fingerprint": fingerprint, "files": [relative(p) for p in files],
                                                 "chunks": chunks}, ensure_ascii=False).encode())
        meta = json.loads(meta_path.read_text())
        if dense and not (index_dir / "dense.npy").exists():
            model, _ = EMBEDDER.get()
            with EMBEDDER.run_lock:
                vectors = model.encode([c["text"] for c in meta["chunks"]], batch_size=16,
                                       normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
            buffer = io.BytesIO()
            np.save(buffer, vectors.astype(np.float32))
            _atomic_write(index_dir / "dense.npy", buffer.getvalue())
    return index_dir, meta


def _bm25(query_tokens: list[str], docs: list[list[str]], k1: float = 1.5, b: float = 0.75) -> np.ndarray:
    n = len(docs)
    avgdl = sum(len(d) for d in docs) / max(n, 1)
    df = Counter(t for d in docs for t in set(d))
    scores = np.zeros(n)
    for i, doc in enumerate(docs):
        tf = Counter(doc)
        for term in set(query_tokens):
            if term not in tf:
                continue
            idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
            freq = tf[term]
            scores[i] += idf * freq * (k1 + 1) / (freq + k1 * (1 - b + b * len(doc) / avgdl))
    return scores


@tool("rag_search", """
Retrieve the most relevant passages from a corpus of files in the workspace (a directory or single file:
txt/md/html/json/csv/pdf/docx/pptx). Hybrid ranking: BM25 keyword scores (jieba for Chinese) and bge-m3
multilingual dense embeddings, fused with reciprocal rank fusion. Each hit cites file, page and character span.
The index is built on first use and cached.
""", kind="model")
def rag_search(
    corpus: Annotated[str, Field(description="Workspace directory (or file) to search")],
    query: Annotated[str, Field(description="Natural-language or keyword query")],
    top_k: Annotated[int, Field(ge=1, le=50)] = 5,
    mode: Annotated[Literal["hybrid", "bm25", "dense"], Field(description="Ranking method")] = "hybrid",
    file_glob: Annotated[str, Field(description="Glob under the corpus directory")] = "**/*",
    chunk_chars: Annotated[int, Field(ge=200, le=4000)] = 800,
    chunk_overlap: Annotated[int, Field(ge=0, le=1000)] = 120,
    max_chars_per_hit: Annotated[int, Field(ge=100, le=4000)] = 1200,
) -> dict:
    require(query.strip() != "", "query is empty")
    files = _collect(corpus, file_glob)
    index_dir, meta = _build_index(files, chunk_chars, min(chunk_overlap, chunk_chars // 2), dense=mode != "bm25")
    chunks = meta["chunks"]
    rankings: dict[str, np.ndarray] = {}
    scores: dict[str, np.ndarray] = {}
    if mode in ("hybrid", "bm25"):
        bm25 = _bm25(_tokens(query), [_tokens(c["text"]) for c in chunks])
        scores["bm25"], rankings["bm25"] = bm25, np.argsort(-bm25, kind="stable")
    if mode in ("hybrid", "dense"):
        model, _ = EMBEDDER.get()
        with EMBEDDER.run_lock:
            q = model.encode([query], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)[0]
        dense = np.load(index_dir / "dense.npy") @ q
        scores["dense"], rankings["dense"] = dense, np.argsort(-dense, kind="stable")
    if mode == "hybrid":
        fused = np.zeros(len(chunks))
        for name, order in rankings.items():
            ranks = np.empty(len(order))
            ranks[order] = np.arange(1, len(order) + 1)
            contribution = 1.0 / (60 + ranks)
            if name == "bm25":
                contribution[scores["bm25"] <= 0] = 0.0  # no keyword match: no evidence, not a low rank
            fused += contribution
        final = np.argsort(-fused, kind="stable")
    else:
        final = rankings[mode]
    hits = []
    for rank, idx in enumerate(final[:top_k], 1):
        chunk = chunks[int(idx)]
        if mode == "bm25" and scores["bm25"][idx] <= 0:
            break
        hits.append({
            "rank": rank, "chunk_id": chunk["id"], "file": chunk["file"], "page": chunk["page"],
            "char_span": [chunk["char_start"], chunk["char_end"]],
            "scores": {name: round(float(values[idx]), 5) for name, values in scores.items()},
            "text": chunk["text"][:max_chars_per_hit],
        })
    return {"corpus": corpus, "files_indexed": len(meta["files"]), "chunks_indexed": len(chunks),
            "mode": mode, "embedding_model": MODEL_REPOS["rag_search"] if mode != "bm25" else None,
            "index_id": meta["fingerprint"], "hits": hits}
