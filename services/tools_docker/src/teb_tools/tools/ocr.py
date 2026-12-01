"""OCR with RapidOCR (PaddleOCR PP-OCR detection/recognition models on ONNX Runtime)."""

from typing import Annotated, Literal

import os
import numpy as np
from PIL import Image
from pydantic import Field

from teb_tools.core.errors import ToolError
from teb_tools.core.images import load_image, parse_bbox
from teb_tools.core.models import ModelSlot
from teb_tools.core.registry import tool
from teb_tools.core.workspace import relative


def _load_engine():
    from rapidocr import RapidOCR

    try:
        from rapidocr import OCRVersion

        engine = RapidOCR(params={"Det.ocr_version": OCRVersion.PPOCRV5, "Rec.ocr_version": OCRVersion.PPOCRV5})
        # rapidocr >= 3.10 accepts this config and only rejects it ("Invalid OCR configuration": its default
        # model_type became "small", which PP-OCRv5 lacks) on the first recognition, after this fallback has been
        # passed; probe once so the fallback still applies. Every recorded gold path used "rapidocr-default".
        engine(np.full((32, 32, 3), 255, dtype=np.uint8))
        return engine, "PP-OCRv5"
    except Exception:  # noqa: BLE001 - older rapidocr builds lack v5 configs; fall back to defaults
        threads = int(os.environ.get("TEB_OCR_THREADS", "0") or 0)
        if threads > 0:
            return RapidOCR(params={"EngineConfig.onnxruntime.intra_op_num_threads": threads,
                                    "EngineConfig.onnxruntime.inter_op_num_threads": 1}), "rapidocr-default"
        return RapidOCR(), "rapidocr-default"


# RapidOCR selects its own ONNX providers; do not infer its device from TEB_DEVICE.
ENGINE = ModelSlot(_load_engine, name="ocr", backend="rapidocr/onnxruntime",
                  describe=lambda value: {"engine": value[1]})


def _group_lines(items: list[dict]) -> list[list[dict]]:
    """Group word boxes into visual lines by vertical overlap, then order left to right."""
    lines: list[list[dict]] = []
    for item in sorted(items, key=lambda it: (it["bbox"][1] + it["bbox"][3]) / 2):
        top, bottom = item["bbox"][1], item["bbox"][3]
        height = max(bottom - top, 1)
        for line in lines:
            l_top = min(i["bbox"][1] for i in line)
            l_bottom = max(i["bbox"][3] for i in line)
            overlap = min(bottom, l_bottom) - max(top, l_top)
            if overlap > 0.5 * min(height, l_bottom - l_top):
                line.append(item)
                break
        else:
            lines.append([item])
    return [sorted(line, key=lambda it: it["bbox"][0]) for line in lines]


def _join(line: list[dict]) -> str:
    text = ""
    for item in line:
        piece = item["text"]
        if text and (text[-1].isascii() and text[-1].isalnum()) and (piece[:1].isascii() and piece[:1].isalnum()):
            text += " "
        elif text and not text.endswith(" "):
            text += " " if piece[:1].isascii() else ""
        text += piece
    return text


@tool("ocr", """
Recognise printed/scene text (Chinese + English, PP-OCRv5 via RapidOCR). Returns text boxes with confidence
and pixel coordinates in the original image, plus the text reassembled into reading-order lines.
Restrict to a region with bbox; upscale small text with upscale=2..4. Output is a model estimate: check low scores.
""", kind="model")
def ocr(
    path: Annotated[str, Field(description="Workspace image path")],
    bbox: Annotated[list[float] | None, Field(description="Optional region [left, top, right, bottom]")] = None,
    min_score: Annotated[float, Field(ge=0, le=1, description="Drop boxes below this confidence")] = 0.5,
    upscale: Annotated[float, Field(ge=1, le=4)] = 1.0,
    detail: Annotated[Literal["lines", "boxes", "text"], Field(description="text = only the joined text")] = "boxes",
    max_boxes: Annotated[int, Field(ge=1, le=2000)] = 300,
) -> dict:
    loaded = load_image(path)
    width, height = loaded.info["width"], loaded.info["height"]
    left, top, right, bottom = parse_bbox(bbox, width, height)
    region = loaded.image.crop((left, top, right, bottom))
    if upscale > 1:
        region = region.resize((round(region.width * upscale), round(region.height * upscale)), Image.LANCZOS)
    engine, version = ENGINE.get()
    with ENGINE.run_lock:
        output = engine(np.asarray(region)[:, :, ::-1].copy())  # RapidOCR expects BGR arrays
    boxes = getattr(output, "boxes", None)
    texts = getattr(output, "txts", None)
    scores = getattr(output, "scores", None)
    if boxes is None or texts is None:
        boxes, texts, scores = [], [], []
    items = []
    for box, text, score in zip(boxes, texts, scores):
        if score < min_score or not str(text).strip():
            continue
        points = [[round(float(x) / upscale + left, 1), round(float(y) / upscale + top, 1)] for x, y in box]
        xs, ys = [p[0] for p in points], [p[1] for p in points]
        items.append({"text": str(text), "score": round(float(score), 4), "polygon": points,
                      "bbox": [min(xs), min(ys), max(xs), max(ys)]})
    lines = _group_lines(items)
    line_texts = [_join(line) for line in lines]
    result: dict = {"path": relative(loaded.path), "image_size": [width, height], "region": [left, top, right, bottom],
                    "engine": f"RapidOCR {version}", "box_count": len(items), "text": "\n".join(line_texts)}
    if detail == "lines":
        result["lines"] = [{"text": t, "bbox": [min(i["bbox"][0] for i in line), min(i["bbox"][1] for i in line),
                                                 max(i["bbox"][2] for i in line), max(i["bbox"][3] for i in line)],
                            "min_score": min(i["score"] for i in line)} for t, line in zip(line_texts, lines)]
    elif detail == "boxes":
        result["boxes"] = items[:max_boxes]
        result["boxes_truncated"] = len(items) > max_boxes
    if not items and output is None:
        raise ToolError("TOOL_FAILED", "OCR engine returned no output")
    return result
