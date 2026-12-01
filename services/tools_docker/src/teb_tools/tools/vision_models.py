"""Open-vocabulary object detection (Grounding DINO) and chart-to-table extraction (DePlot)."""

from typing import Annotated

from PIL import Image, ImageDraw
from pydantic import Field

from teb_tools.core.errors import ToolError, require
from teb_tools.core.images import load_image, parse_bbox
from teb_tools.core.models import MODEL_REPOS, ModelSlot, manifest, pick_device, snapshot_path
from teb_tools.core.registry import tool
from teb_tools.core.result import ReturnedImage, ToolResult
from teb_tools.core.workspace import output_path, relative
from teb_tools.tools.vision_measure import font


def _load_grounding_dino():
    import torch
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    path = snapshot_path(MODEL_REPOS["object_detect"])
    device = pick_device(2500)
    processor = AutoProcessor.from_pretrained(path)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(path).to(device).eval()
    return processor, model, device, torch


DETECTOR = ModelSlot(_load_grounding_dino, name="object_detect", backend="torch",
                     describe=lambda value: {"device": value[2]})


def _detect(image: Image.Image, labels: list[str], box_threshold: float, text_threshold: float) -> list[dict]:
    processor, model, device, torch = DETECTOR.get()
    prompt = " . ".join(label.strip().lower() for label in labels) + " ."
    inputs = processor(images=image, text=prompt, return_tensors="pt").to(device)
    with DETECTOR.run_lock, torch.inference_mode():
        outputs = model(**inputs)
    processed = processor.post_process_grounded_object_detection(
        outputs, inputs["input_ids"], threshold=box_threshold, text_threshold=text_threshold,
        target_sizes=[(image.height, image.width)])[0]
    phrases = processed.get("text_labels", processed.get("labels"))
    found = []
    for box, score, phrase in zip(processed["boxes"].tolist(), processed["scores"].tolist(), phrases):
        label = _match_label(str(phrase), labels)
        if label is not None:
            found.append({"label": label, "phrase": str(phrase), "score": float(score), "bbox": box})
    return found


def _match_label(phrase: str, labels: list[str]) -> str | None:
    """Grounding DINO returns sub-phrases of the prompt; map each back to one requested label."""
    phrase = phrase.strip().lower()
    if not phrase:
        return None
    for label in labels:
        if phrase == label.strip().lower():
            return label
    best, best_overlap = None, 0
    words = set(phrase.split())
    for label in labels:
        overlap = len(words & set(label.lower().split()))
        if overlap > best_overlap:
            best, best_overlap = label, overlap
    return best


def _tiles(width: int, height: int, size: int, overlap: float) -> list[tuple[int, int, int, int]]:
    step = max(1, int(size * (1 - overlap)))
    xs = list(range(0, max(width - size, 0) + 1, step)) or [0]
    ys = list(range(0, max(height - size, 0) + 1, step)) or [0]
    if xs[-1] + size < width:
        xs.append(width - size)
    if ys[-1] + size < height:
        ys.append(height - size)
    return [(x, y, min(x + size, width), min(y + size, height)) for y in ys for x in xs]


def _nms(detections: list[dict], iou: float) -> list[dict]:
    import torch
    from torchvision.ops import batched_nms

    if not detections:
        return []
    labels = sorted({d["label"] for d in detections})
    boxes = torch.tensor([d["bbox"] for d in detections], dtype=torch.float32)
    scores = torch.tensor([d["score"] for d in detections], dtype=torch.float32)
    idxs = torch.tensor([labels.index(d["label"]) for d in detections])
    keep = batched_nms(boxes, scores, idxs, iou).tolist()
    return [detections[i] for i in keep]


@tool("object_detect", """
Detect and count objects described in free text (Grounding DINO, open vocabulary), e.g. labels=["person", "car"].
Returns boxes [left, top, right, bottom] in original pixels with confidence, and per-label counts.
tile=true runs overlapping tiles and merges them (better for many small objects in large images).
Counts are model estimates: dense crowds, occlusion and thresholds change them; annotate=true shows the boxes.
""", kind="model")
def object_detect(
    path: Annotated[str, Field(description="Workspace image path")],
    labels: Annotated[list[str], Field(description="Object names to find (1-20), in English")],
    box_threshold: Annotated[float, Field(ge=0.05, le=0.95)] = 0.3,
    text_threshold: Annotated[float, Field(ge=0.05, le=0.95)] = 0.25,
    bbox: Annotated[list[float] | None, Field(description="Optional region [left, top, right, bottom]")] = None,
    tile: bool = False,
    tile_size: Annotated[int, Field(ge=320, le=2048)] = 800,
    nms_iou: Annotated[float, Field(ge=0.1, le=0.95)] = 0.5,
    annotate: bool = False,
    max_detections: Annotated[int, Field(ge=1, le=1000)] = 300,
) -> ToolResult:
    require(1 <= len(labels) <= 20 and all(label.strip() for label in labels), "give 1-20 non-empty labels")
    loaded = load_image(path)
    width, height = loaded.info["width"], loaded.info["height"]
    left, top, right, bottom = parse_bbox(bbox, width, height)
    region = loaded.image.crop((left, top, right, bottom))
    windows = _tiles(region.width, region.height, tile_size, 0.25) if tile else [(0, 0, region.width, region.height)]
    detections = []
    for wx0, wy0, wx1, wy1 in windows:
        for det in _detect(region.crop((wx0, wy0, wx1, wy1)), labels, box_threshold, text_threshold):
            x0, y0, x1, y1 = det["bbox"]
            det["bbox"] = [x0 + wx0 + left, y0 + wy0 + top, x1 + wx0 + left, y1 + wy0 + top]
            detections.append(det)
    detections = _nms(detections, nms_iou)
    detections.sort(key=lambda d: -d["score"])
    counts = {label: sum(1 for d in detections if d["label"] == label) for label in labels}
    for det in detections:
        det["bbox"] = [round(v, 1) for v in det["bbox"]]
        det["score"] = round(det["score"], 4)
    _, _, device, _ = DETECTOR.get()
    data = {
        "path": relative(loaded.path), "image_size": [width, height], "region": [left, top, right, bottom],
        "model": MODEL_REPOS["object_detect"], "model_revision": manifest().get(MODEL_REPOS["object_detect"], {}).get("revision"),
        "device": device, "tiles": len(windows), "box_threshold": box_threshold, "text_threshold": text_threshold,
        "counts": counts, "total": len(detections),
        "detections": detections[:max_detections], "detections_truncated": len(detections) > max_detections,
    }
    images = []
    if annotate:
        canvas = loaded.image.copy()
        draw = ImageDraw.Draw(canvas)
        stroke = max(2, round(max(width, height) / 500))
        label_font = font(max(12, round(max(width, height) / 70)))
        for i, det in enumerate(detections):
            x0, y0, x1, y1 = det["bbox"]
            # Dark halo under a bright box keeps outlines visible on any background colour.
            draw.rectangle([x0, y0, x1, y1], outline=(0, 0, 0), width=stroke + 2)
            draw.rectangle([x0, y0, x1, y1], outline=(0, 255, 0), width=stroke)
            draw.text((x0 + 2, y0 + 2), f"{i + 1}", fill=(255, 255, 0), font=label_font, stroke_width=2, stroke_fill=(0, 0, 0))
        target = output_path(None, "detect", ".png")
        canvas.save(target)
        data["annotated_image"] = relative(target)
        images.append(ReturnedImage(target, "detections"))
    return ToolResult(data=data, images=images)


def _load_deplot():
    import torch
    from transformers import Pix2StructForConditionalGeneration, Pix2StructProcessor

    path = snapshot_path(MODEL_REPOS["chart_extract"])
    device = pick_device(2500)
    processor = Pix2StructProcessor.from_pretrained(path)
    model = Pix2StructForConditionalGeneration.from_pretrained(path).to(device).eval()
    return processor, model, device, torch


DEPLOT = ModelSlot(_load_deplot, name="chart_extract", backend="torch",
                  describe=lambda value: {"device": value[2]})
_DEPLOT_PROMPT = "Generate underlying data table of the figure below:"


def _to_number(cell: str):
    text = cell.strip().replace(",", "").removesuffix("%")
    try:
        return float(text)
    except ValueError:
        return cell.strip()


@tool("chart_extract", """
Convert a chart image (bar/line/pie/table-like plots) into its underlying data table with DePlot
(google/deplot, Pix2Struct). Returns title, header and rows with numbers parsed where possible, plus the raw
linearised output. Values are model estimates — verify key numbers against axis ticks/labels when they matter.
""", kind="model")
def chart_extract(
    path: Annotated[str, Field(description="Workspace image path of the chart")],
    bbox: Annotated[list[float] | None, Field(description="Optional chart region [left, top, right, bottom]")] = None,
    max_new_tokens: Annotated[int, Field(ge=32, le=1024)] = 512,
) -> dict:
    loaded = load_image(path)
    left, top, right, bottom = parse_bbox(bbox, loaded.info["width"], loaded.info["height"])
    image = loaded.image.crop((left, top, right, bottom))
    processor, model, device, torch = DEPLOT.get()
    inputs = processor(images=image, text=_DEPLOT_PROMPT, return_tensors="pt").to(device)
    with DEPLOT.run_lock, torch.inference_mode():
        generated = model.generate(**inputs, max_new_tokens=max_new_tokens)
    raw = processor.decode(generated[0], skip_special_tokens=True)
    lines = [line.strip() for line in raw.replace("<0x0A>", "\n").split("\n") if line.strip()]
    title = None
    if lines and lines[0].upper().startswith("TITLE"):
        title = lines.pop(0).split("|", 1)[-1].strip() or None
    table = [[cell.strip() for cell in line.split("|")] for line in lines]
    header = table[0] if table else []
    rows = [[row[0]] + [_to_number(c) for c in row[1:]] for row in table[1:]]
    if not table:
        raise ToolError("TOOL_FAILED", "DePlot produced no table for this image")
    return {
        "path": relative(loaded.path), "region": [left, top, right, bottom],
        "model": MODEL_REPOS["chart_extract"], "model_revision": manifest().get(MODEL_REPOS["chart_extract"], {}).get("revision"),
        "device": device, "title": title, "header": header, "rows": rows, "raw": raw,
        "generation_hit_token_limit": int(generated.shape[-1]) >= max_new_tokens,
    }

