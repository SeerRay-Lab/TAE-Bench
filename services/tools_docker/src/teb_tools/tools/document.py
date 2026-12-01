"""Page-addressable document access: PDF, DOCX, PPTX, XLSX, CSV and plain text."""

import csv
import hashlib
import io
import json
import os
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Annotated, Literal

import regex
from pydantic import Field

from teb_tools.core import config
from teb_tools.core.errors import ToolError, require
from teb_tools.core.registry import tool
from teb_tools.core.result import ReturnedImage, ToolResult
from teb_tools.core.workspace import output_path, relative, resolve_path

PDF = {".pdf"}
PAGED_OFFICE = {".docx", ".doc", ".odt", ".rtf", ".pptx", ".ppt", ".odp"}
SHEETS = {".xlsx", ".xlsm", ".xls", ".ods"}
DELIMITED = {".csv", ".tsv"}
TEXT = {".txt", ".md", ".json", ".html", ".htm", ".xml", ".log"}
DEFAULT_MAX_CHARS = 8000

_office_lock = threading.Lock()
PDFIUM_LOCK = threading.RLock()   # serialises every pdfium use in this process (document, rag_search)


def _kind(path: Path) -> str:
    suffix = path.suffix.lower()
    for name, group in (("pdf", PDF), ("office", PAGED_OFFICE), ("sheet", SHEETS), ("delimited", DELIMITED), ("text", TEXT)):
        if suffix in group:
            return name
    raise ToolError("UNSUPPORTED_FORMAT", f"unsupported document type '{suffix}'")


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _libreoffice_convert(path: Path, target_ext: str) -> Path:
    """Convert with headless LibreOffice, cached by content hash. Used for Office pagination/recalc."""
    cache_dir = config.CACHE_DIR / "docconv"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached = cache_dir / f"{_sha(path)}.{target_ext}"
    if cached.exists():
        return cached
    if shutil.which("soffice") is None:
        raise ToolError("TOOL_FAILED", "LibreOffice (soffice) is not installed")
    with _office_lock, tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        source = tmp_path / f"input{path.suffix.lower()}"
        shutil.copyfile(path, source)
        cmd = ["soffice", f"-env:UserInstallation=file://{tmp_path}/profile", "--headless", "--norestore",
               "--convert-to", target_ext, "--outdir", str(tmp_path / "out"), str(source)]
        try:
            subprocess.run(cmd, capture_output=True, timeout=180, check=False)
        except subprocess.TimeoutExpired as exc:
            raise ToolError("TOOL_FAILED", "LibreOffice conversion exceeded 180s") from exc
        produced = tmp_path / "out" / f"input.{target_ext}"
        if not produced.exists():
            raise ToolError("TOOL_FAILED", f"LibreOffice could not convert {path.name} to {target_ext}")
        partial = cached.with_name(f"{cached.name}.{os.getpid()}.{threading.get_ident()}.tmp")  # replicas share /cache
        shutil.copyfile(produced, partial)
        os.replace(partial, cached)
    return cached


def _pdf_for(path: Path) -> tuple[Path, bool]:
    if _kind(path) == "pdf":
        return path, False
    require(_kind(path) == "office", f"{path.suffix} has no pages; use read_sheet or lines")
    return _libreoffice_convert(path, "pdf"), True


def _open_pdf(path: Path):
    import pypdfium2 as pdfium

    try:
        return pdfium.PdfDocument(str(path))
    except pdfium.PdfiumError as exc:
        raise ToolError("UNSUPPORTED_FORMAT", f"cannot open PDF: {exc}") from exc


def _page_text(pdf, index: int) -> str:
    page = pdf[index]
    textpage = page.get_textpage()
    try:
        text = textpage.get_text_bounded().replace("\r\n", "\n").replace("\r", "\n")
        # pdfium reports hyphens (e.g. at line-break opportunities) as U+0002; drop other control characters.
        text = text.replace("\x02", "-")
        return "".join(ch for ch in text if ch >= " " or ch in "\n\t")
    finally:
        textpage.close()
        page.close()


def _read_text_file(path: Path) -> str:
    raw = path.read_bytes()
    for encoding in ("utf-8", "utf-8-sig", "gb18030"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _pages_range(start: int, end: int | None, total: int, cap: int = 20) -> range:
    require(1 <= start <= total, f"page {start} out of range 1..{total}")
    last = min(end or start, total, start + cap - 1)
    require(last >= start, "end_page must be >= start_page")
    return range(start, last + 1)


def _clip(text: str, max_chars: int) -> tuple[str, bool]:
    return (text, False) if len(text) <= max_chars else (text[:max_chars], True)


def _cell_ref(col: int, row: int) -> str:
    from openpyxl.utils import get_column_letter

    return f"{get_column_letter(col)}{row}"


def _load_workbook(path: Path):
    import openpyxl

    suffix = path.suffix.lower()
    source = path if suffix in (".xlsx", ".xlsm") else _libreoffice_convert(path, "xlsx")
    try:
        formulas = openpyxl.load_workbook(source, data_only=False, read_only=False)
        values = openpyxl.load_workbook(source, data_only=True, read_only=False)
    except Exception as exc:  # noqa: BLE001 - openpyxl raises zipfile/KeyError/ValueError variants
        raise ToolError("UNSUPPORTED_FORMAT", f"cannot open workbook: {type(exc).__name__}") from exc
    return formulas, values, source


@tool("document", """
Read documents page by page instead of loading everything. Supports PDF, DOCX/DOC/ODT/RTF and PPTX/PPT
(paginated exactly as printed via LibreOffice), XLSX/XLS/ODS, CSV/TSV and plain text.
ops:
- inspect: type, page/slide count, sheets with dimensions, metadata, whether the PDF has a text layer.
- read: text of start_page..end_page (max 20 pages, max_chars per call; next_page tells where to continue).
  For text/CSV files use lines instead.
- search: find a literal query (or use_regex=true) across all pages/sheets; returns page numbers and snippets.
- render_page: rasterise one page to an image you can look at (for charts, scans, layout); optional bbox crop.
- tables: tables on a page as rows — exact cell structure for DOCX, ruled (bordered) tables for PDF/PPTX
  (borderless PDF tables are not detected; use read).
- read_sheet: cell values (and formulas) of a sheet range such as A1:F30; formulas without cached values are
  recalculated with LibreOffice. For CSV: rows start_row..end_row.
- lines: lines start_line..end_line of a text/CSV/Markdown file.
Pages are 1-based.
""")
def document(
    op: Annotated[Literal["inspect", "read", "search", "render_page", "tables", "read_sheet", "lines"], Field(description="Operation")],
    path: Annotated[str, Field(description="Workspace document path")],
    start_page: Annotated[int, Field(ge=1)] = 1,
    end_page: Annotated[int | None, Field(ge=1)] = None,
    page: Annotated[int, Field(ge=1, description="render_page/tables: page number")] = 1,
    query: Annotated[str | None, Field(description="search: text or regex")] = None,
    use_regex: Annotated[bool, Field(description="search: treat query as a regex")] = False,
    case_sensitive: bool = False,
    dpi: Annotated[int, Field(ge=36, le=300)] = 110,
    bbox: Annotated[list[float] | None, Field(description="render_page: crop [left, top, right, bottom] in rendered pixels")] = None,
    sheet: Annotated[str | None, Field(description="read_sheet: sheet name (default first)")] = None,
    cell_range: Annotated[str | None, Field(description="read_sheet: e.g. 'A1:D20' (default first 50 rows x 26 cols)")] = None,
    start_row: Annotated[int, Field(ge=1)] = 1,
    end_row: Annotated[int | None, Field(ge=1)] = None,
    start_line: Annotated[int, Field(ge=1)] = 1,
    end_line: Annotated[int | None, Field(ge=1)] = None,
    max_chars: Annotated[int, Field(ge=200, le=50000)] = DEFAULT_MAX_CHARS,
    limit: Annotated[int, Field(ge=1, le=500, description="search: max hits")] = 50,
) -> ToolResult | dict:
    with PDFIUM_LOCK:  # pdfium is not thread-safe: concurrent calls corrupt its global state for good
        file_path = resolve_path(path)
        kind = _kind(file_path)
        rel = relative(file_path)

        if op == "inspect":
            info: dict = {"path": rel, "kind": kind, "suffix": file_path.suffix.lower(), "bytes": file_path.stat().st_size}
            if kind in ("pdf", "office"):
                pdf_path, converted = _pdf_for(file_path)
                pdf = _open_pdf(pdf_path)
                info["pages"] = len(pdf)
                info["paginated_via_libreoffice"] = converted
                sample = "".join(_page_text(pdf, i) for i in range(min(3, len(pdf))))
                info["has_text_layer"] = len(sample.strip()) > 20
                meta = {k: v for k, v in pdf.get_metadata_dict().items() if v}
                info["metadata"] = meta
                first = pdf[0] if len(pdf) else None
                if first is not None:
                    info["page_size_pt"] = [round(v, 1) for v in first.get_size()]
                    first.close()
                pdf.close()
                if file_path.suffix.lower() == ".docx":
                    import docx

                    d = docx.Document(str(file_path))
                    info.update(paragraphs=len(d.paragraphs), tables=len(d.tables),
                                core_title=d.core_properties.title or None, core_author=d.core_properties.author or None)
                if file_path.suffix.lower() == ".pptx":
                    import pptx

                    info["slides"] = len(pptx.Presentation(str(file_path)).slides)
            elif kind == "sheet":
                formulas, _, _ = _load_workbook(file_path)
                info["sheets"] = [{"name": ws.title, "dimensions": ws.dimensions, "max_row": ws.max_row,
                                   "max_column": ws.max_column} for ws in formulas.worksheets]
            else:
                text = _read_text_file(file_path)
                info.update(chars=len(text), lines=text.count("\n") + (1 if text and not text.endswith("\n") else 0))
            return info

        if op == "read":
            require(kind in ("pdf", "office"), "read works on paged documents; use lines or read_sheet")
            pdf_path, converted = _pdf_for(file_path)
            pdf = _open_pdf(pdf_path)
            total = len(pdf)
            pages, used, truncated, next_page = [], 0, False, None
            for number in _pages_range(start_page, end_page, total):
                text = _page_text(pdf, number - 1)
                remaining = max_chars - used
                if remaining <= 0:
                    next_page = number
                    break
                clipped, cut = _clip(text, remaining)
                pages.append({"page": number, "chars": len(text), "text": clipped, "truncated": cut})
                used += len(clipped)
                if cut:
                    truncated, next_page = True, number
                    break
            else:
                last = pages[-1]["page"] if pages else start_page
                next_page = last + 1 if last < total else None
            pdf.close()
            return {"path": rel, "total_pages": total, "paginated_via_libreoffice": converted,
                    "pages": pages, "truncated": truncated, "next_page": next_page}

        if op == "search":
            require(bool(query), "search needs a query")
            flags = 0 if case_sensitive else regex.IGNORECASE
            try:
                pattern = regex.compile(query if use_regex else regex.escape(query), flags)
            except regex.error as exc:
                raise ToolError("INVALID_ARGS", f"invalid regex: {exc}") from exc
            hits, per_location = [], {}

            def scan(location: dict, text: str):
                for m in pattern.finditer(text, timeout=2.0):
                    key = tuple(location.items())
                    per_location[key] = per_location.get(key, 0) + 1
                    if len(hits) < limit:
                        s, e = m.span()
                        hits.append({**location, "match": m.group(0),
                                     "snippet": text[max(0, s - 60):e + 60].replace("\n", " ")})

            try:
                if kind in ("pdf", "office"):
                    pdf_path, _ = _pdf_for(file_path)
                    pdf = _open_pdf(pdf_path)
                    for i in range(len(pdf)):
                        scan({"page": i + 1}, _page_text(pdf, i))
                    pdf.close()
                elif kind == "sheet":
                    formulas, values, _ = _load_workbook(file_path)
                    for ws in values.worksheets:
                        for row in ws.iter_rows():
                            for cell in row:
                                if cell.value is not None:
                                    scan({"sheet": ws.title, "cell": cell.coordinate}, str(cell.value))
                else:
                    for number, line in enumerate(_read_text_file(file_path).splitlines(), 1):
                        scan({"line": number}, line)
            except TimeoutError as exc:
                raise ToolError("EXEC_TIMEOUT", "search regex exceeded 2s") from exc
            return {"path": rel, "query": query, "total_matches": sum(per_location.values()),
                    "locations_with_matches": [{**dict(k), "count": v} for k, v in list(per_location.items())[:200]],
                    "hits": hits, "truncated": sum(per_location.values()) > len(hits)}

        if op == "render_page":
            require(kind in ("pdf", "office"), "render_page needs a paged document")
            pdf_path, _ = _pdf_for(file_path)
            pdf = _open_pdf(pdf_path)
            total = len(pdf)
            require(1 <= page <= total, f"page {page} out of range 1..{total}")
            pdf_page = pdf[page - 1]
            bitmap = pdf_page.render(scale=dpi / 72)
            image = bitmap.to_pil().convert("RGB")
            pdf_page.close()
            pdf.close()
            full_size = list(image.size)
            if bbox:
                from teb_tools.core.images import parse_bbox

                image = image.crop(parse_bbox(bbox, image.width, image.height))
            target = output_path(None, f"page{page}", ".png")
            image.save(target)
            return ToolResult(data={"path": rel, "page": page, "total_pages": total, "dpi": dpi,
                                    "rendered_size": full_size, "bbox": bbox, "saved_to": relative(target)},
                              images=[ReturnedImage(target, f"page {page}")])

        if op == "tables":
            require(kind in ("pdf", "office"), "tables needs a paged document")
            import pdfplumber

            pdf_path, _ = _pdf_for(file_path)
            pdf = _open_pdf(pdf_path)
            total = len(pdf)
            require(1 <= page <= total, f"page {page} out of range 1..{total}")
            page_text = regex.sub(r"\s+", "", _page_text(pdf, page - 1))
            pdf.close()
            tables, method = [], None
            if file_path.suffix.lower() == ".docx":
                # Exact cell structure from the DOCX; a table belongs to this page if its first row is printed here.
                import docx

                for table in docx.Document(str(file_path)).tables:
                    rows = [[cell.text for cell in row.cells] for row in table.rows]
                    header = regex.sub(r"\s+", "", "".join(rows[0])) if rows else ""
                    if header and header in page_text:
                        tables.append(rows)
                method = "docx_structure" if tables else None
            if not tables:
                # Only ruled tables are extracted from PDFs: text-alignment heuristics shred prose on mixed pages.
                # Borderless tables still appear line by line in `read` output.
                with pdfplumber.open(str(pdf_path)) as plumber:
                    tables = plumber.pages[page - 1].extract_tables()
                method = "pdf_ruling_lines"
            payload = [{"index": i, "rows": len(t), "columns": max((len(r) for r in t), default=0), "data": t}
                       for i, t in enumerate(tables)]
            size = len(json.dumps(payload, ensure_ascii=False))
            if size > max_chars * 4:
                payload = [{**t, "data": t["data"][:50]} for t in payload]
            return {"path": rel, "page": page, "table_count": len(tables), "method": method, "tables": payload,
                    "truncated": size > max_chars * 4}

        if op == "read_sheet":
            if kind == "delimited":
                text = _read_text_file(file_path)
                try:
                    dialect = csv.Sniffer().sniff(text[:5000], delimiters=",\t;|")
                except csv.Error:
                    dialect = csv.excel_tab if file_path.suffix.lower() == ".tsv" else csv.excel
                rows = list(csv.reader(io.StringIO(text), dialect))
                last = min(end_row or start_row + 49, len(rows), start_row + 999)
                return {"path": rel, "total_rows": len(rows), "start_row": start_row, "end_row": last,
                        "delimiter": dialect.delimiter, "rows": rows[start_row - 1:last]}
            require(kind == "sheet", "read_sheet needs a spreadsheet or CSV")
            formulas, values, source = _load_workbook(file_path)
            names = [ws.title for ws in formulas.worksheets]
            name = sheet or names[0]
            require(name in names, f"sheet '{name}' not found; sheets: {names}")
            ws_f, ws_v = formulas[name], values[name]
            ref = cell_range or f"A1:{_cell_ref(min(ws_f.max_column, 26), min(ws_f.max_row, 50))}"
            try:
                cells_f, cells_v = ws_f[ref], ws_v[ref]
            except ValueError as exc:
                raise ToolError("INVALID_ARGS", f"invalid range {ref}") from exc
            if not isinstance(cells_f, tuple):
                cells_f, cells_v = ((cells_f,),), ((cells_v,),)
            elif cells_f and not isinstance(cells_f[0], tuple):
                cells_f, cells_v = (cells_f,), (cells_v,)
            require(sum(len(r) for r in cells_f) <= 5000, "range larger than 5000 cells; request a smaller range")
            missing_cache = any(isinstance(cf.value, str) and cf.value.startswith("=") and cv.value is None
                                for rf, rv in zip(cells_f, cells_v) for cf, cv in zip(rf, rv))
            recalculated = False
            if missing_cache:
                import openpyxl

                recalculated_path = _libreoffice_convert(source, "xlsx")
                ws_v = openpyxl.load_workbook(recalculated_path, data_only=True)[name]
                cells_v = ws_v[ref]
                if not isinstance(cells_v, tuple):
                    cells_v = ((cells_v,),)
                elif cells_v and not isinstance(cells_v[0], tuple):
                    cells_v = (cells_v,)
                recalculated = True
            rows_out, formulas_out = [], {}
            for rf, rv in zip(cells_f, cells_v):
                row_values = []
                for cf, cv in zip(rf, rv):
                    value = cv.value
                    row_values.append(value if isinstance(value, (int, float, str, bool)) or value is None else str(value))
                    if isinstance(cf.value, str) and cf.value.startswith("="):
                        formulas_out[cf.coordinate] = cf.value
                rows_out.append(row_values)
            return {"path": rel, "sheet": name, "sheets": names, "range": ref, "rows": rows_out,
                    "formulas": formulas_out, "recalculated_with_libreoffice": recalculated,
                    "sheet_dimensions": ws_f.dimensions}

        if op == "lines":
            require(kind in ("text", "delimited"), "lines works on text files; use read for paged documents")
            lines = _read_text_file(file_path).splitlines()
            last = min(end_line or start_line + 199, len(lines), start_line + 1999)
            require(start_line <= max(len(lines), 1), f"start_line beyond {len(lines)} lines")
            out, used = [], 0
            for number in range(start_line, last + 1):
                used += len(lines[number - 1])
                if used > max_chars and out:
                    last = number - 1
                    break
                out.append({"n": number, "text": lines[number - 1]})
            return {"path": rel, "total_lines": len(lines), "start_line": start_line, "end_line": last,
                    "lines": out, "next_line": last + 1 if last < len(lines) else None}

        raise ToolError("INVALID_ARGS", f"unknown op {op}")
