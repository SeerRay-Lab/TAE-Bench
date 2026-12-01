"""Barcode/QR decoding (zxing-cpp with zbar fallback) and metadata extraction (ExifTool)."""

import json
import shutil
import subprocess
from typing import Annotated

from PIL import Image
from pydantic import Field

from teb_tools.core.errors import ToolError
from teb_tools.core.images import load_image, parse_bbox
from teb_tools.core.registry import tool
from teb_tools.core.workspace import relative, resolve_path


def _zxing(image: Image.Image, offset: tuple[int, int], scale: float) -> list[dict]:
    import zxingcpp

    found = []
    for result in zxingcpp.read_barcodes(image, try_rotate=True, try_downscale=True, try_invert=True):
        position = result.position
        corners = [[(p.x / scale) + offset[0], (p.y / scale) + offset[1]] for p in
                   (position.top_left, position.top_right, position.bottom_right, position.bottom_left)]
        found.append({
            "format": str(result.format).split(".")[-1],
            "text": result.text,
            "bytes_hex": result.bytes.hex() if result.content_type != zxingcpp.ContentType.Text else None,
            "content_type": str(result.content_type).split(".")[-1],
            "corners": [[round(x, 1), round(y, 1)] for x, y in corners],
            "orientation_deg": result.orientation,
            "symbology_identifier": result.symbology_identifier,
            "ec_level": result.ec_level or None,
            "engine": "zxing-cpp",
        })
    return found


def _zbar(image: Image.Image, offset: tuple[int, int], scale: float) -> list[dict]:
    from pyzbar import pyzbar

    found = []
    for symbol in pyzbar.decode(image):
        rect = symbol.rect
        left, top = rect.left / scale + offset[0], rect.top / scale + offset[1]
        right, bottom = left + rect.width / scale, top + rect.height / scale
        try:
            text = symbol.data.decode("utf-8")
        except UnicodeDecodeError:
            text = None
        found.append({
            "format": symbol.type,
            "text": text,
            "bytes_hex": symbol.data.hex() if text is None else None,
            "content_type": "Text" if text is not None else "Binary",
            "corners": [[left, top], [right, top], [right, bottom], [left, bottom]],
            "orientation_deg": None,
            "symbology_identifier": None,
            "ec_level": None,
            "engine": "zbar",
        })
    return found


@tool("barcode_decode", """
Decode every QR code, Data Matrix, Aztec, PDF417 and 1D barcode (EAN-13/UPC/Code128/Code39/ITF/...) in an image.
Uses zxing-cpp (rotation/inversion/downscale search), then retries upscaled and with zbar if nothing is found.
Returns decoded text, symbology, corner coordinates (image pixels) and error-correction level.
An image with no code returns count=0 (not an error).
""")
def barcode_decode(
    path: Annotated[str, Field(description="Workspace image path")],
    bbox: Annotated[list[float] | None, Field(description="Optional region [left, top, right, bottom] in pixels")] = None,
) -> dict:
    loaded = load_image(path)
    left, top, right, bottom = parse_bbox(bbox, loaded.info["width"], loaded.info["height"])
    region = loaded.image.crop((left, top, right, bottom))
    attempts = []
    codes = _zxing(region, (left, top), 1.0)
    attempts.append("zxing")
    if not codes:
        for factor in (2.0, 3.0):
            if max(region.size) * factor > 6000:
                break
            upscaled = region.resize((int(region.width * factor), int(region.height * factor)), Image.LANCZOS)
            codes = _zxing(upscaled, (left, top), factor)
            attempts.append(f"zxing@x{factor:g}")
            if codes:
                break
    if not codes:
        codes = _zbar(region, (left, top), 1.0)
        attempts.append("zbar")
    return {"path": relative(loaded.path), "image_size": [loaded.info["width"], loaded.info["height"]],
            "count": len(codes), "codes": codes, "attempts": attempts}


# Curated fields: group-qualified keys from `exiftool -G1` in priority order per output field.
_CURATED = {
    "file_type": ["File:FileType"],
    "mime_type": ["File:MIMEType"],
    "image_width": ["Composite:ImageSize", "File:ImageWidth", "ExifIFD:ExifImageWidth", "PNG:ImageWidth"],
    "orientation": ["IFD0:Orientation"],
    "make": ["IFD0:Make", "QuickTime:Make", "Keys:Make"],
    "model": ["IFD0:Model", "QuickTime:Model", "Keys:Model"],
    "lens_model": ["ExifIFD:LensModel", "Composite:LensID"],
    "software": ["IFD0:Software"],
    "artist": ["IFD0:Artist", "XMP-dc:Creator"],
    "copyright": ["IFD0:Copyright", "XMP-dc:Rights"],
    "description": ["IFD0:ImageDescription", "XMP-dc:Description", "ExifIFD:UserComment"],
    "datetime_original": ["ExifIFD:DateTimeOriginal", "QuickTime:CreateDate", "XMP-exif:DateTimeOriginal", "PNG:CreationTime"],
    "create_date": ["ExifIFD:CreateDate", "QuickTime:CreateDate"],
    "modify_date": ["IFD0:ModifyDate"],
    "offset_time_original": ["ExifIFD:OffsetTimeOriginal", "ExifIFD:OffsetTime"],
    "subsec_time_original": ["ExifIFD:SubSecTimeOriginal"],
    "gps_latitude": ["Composite:GPSLatitude"],
    "gps_longitude": ["Composite:GPSLongitude"],
    "gps_altitude_m": ["Composite:GPSAltitude"],
    "gps_datetime_utc": ["Composite:GPSDateTime"],
    "gps_img_direction_deg": ["GPS:GPSImgDirection"],
    "gps_map_datum": ["GPS:GPSMapDatum"],
    "exposure_time_s": ["ExifIFD:ExposureTime"],
    "f_number": ["ExifIFD:FNumber"],
    "iso": ["ExifIFD:ISO"],
    "focal_length_mm": ["ExifIFD:FocalLength"],
    "focal_length_35mm": ["ExifIFD:FocalLengthIn35mmFormat"],
    "flash": ["ExifIFD:Flash"],
    "duration_s": ["QuickTime:Duration", "Composite:Duration"],
}
MAX_ALL_TAGS = 400
MAX_VALUE_CHARS = 300


@tool("exif", """
Read image/video/audio metadata with ExifTool: capture time (with UTC offset when recorded), GPS latitude/longitude
as signed decimal degrees (south/west negative, WGS-84 per EXIF standard), altitude, camera make/model/lens,
exposure settings, orientation, dimensions, software, duration. Missing fields are null, never guessed.
Use `tags` to fetch specific raw tags (e.g. ["GPSLatitudeRef", "XMP-photoshop:City"]) or all_tags for a capped dump.
""")
def exif(
    path: Annotated[str, Field(description="Workspace file (JPEG/HEIC/PNG/TIFF/RAW/MP4/MOV/MP3/...)")],
    tags: Annotated[list[str] | None, Field(description="Extra raw tag names to return (with or without group prefix)")] = None,
    all_tags: Annotated[bool, Field(description="Return every tag (capped, binary values omitted)")] = False,
) -> dict:
    file_path = resolve_path(path)
    if shutil.which("exiftool") is None:
        raise ToolError("TOOL_FAILED", "exiftool binary is not installed")
    try:
        proc = subprocess.run(["exiftool", "-json", "-n", "-G1", "-a", "-api", "LargeFileSupport=1", str(file_path)],
                              capture_output=True, timeout=30, check=False)
    except subprocess.TimeoutExpired as exc:
        raise ToolError("TOOL_FAILED", "exiftool exceeded 30s") from exc
    try:
        records = json.loads(proc.stdout.decode("utf-8", errors="replace") or "[]")
    except json.JSONDecodeError as exc:
        raise ToolError("TOOL_FAILED", f"exiftool produced invalid output: {proc.stderr[:200]!r}") from exc
    if not records:
        raise ToolError("UNSUPPORTED_FORMAT", "exiftool could not read this file")
    raw: dict = records[0]
    raw.pop("SourceFile", None)
    if raw.get("ExifTool:Error"):
        raise ToolError("UNSUPPORTED_FORMAT", str(raw["ExifTool:Error"]))

    def first(keys: list[str]):
        for key in keys:
            if key in raw and raw[key] not in ("", None):
                return raw[key]
        return None

    curated = {name: first(keys) for name, keys in _CURATED.items()}
    size = curated.pop("image_width")
    parts = size.replace("x", " ").split() if isinstance(size, str) else []
    if len(parts) == 2:  # Composite:ImageSize is "W H" with -n (and "WxH" without)
        curated["image_width"], curated["image_height"] = int(float(parts[0])), int(float(parts[1]))
    else:
        curated["image_width"] = size
        curated["image_height"] = first(["File:ImageHeight", "ExifIFD:ExifImageHeight", "PNG:ImageHeight"])
    curated["has_gps"] = curated["gps_latitude"] is not None and curated["gps_longitude"] is not None
    if curated["datetime_original"] and curated["offset_time_original"]:
        curated["datetime_original_iso"] = (str(curated["datetime_original"])[:19].replace(":", "-", 2).replace(" ", "T")
                                            + str(curated["offset_time_original"]))
    else:
        curated["datetime_original_iso"] = None  # no offset recorded: local time zone is unknown

    result = {"path": relative(file_path), **curated}
    if tags:
        wanted = {}
        for tag in tags:
            matches = {k: v for k, v in raw.items() if k == tag or k.split(":", 1)[-1] == tag}
            wanted[tag] = matches or None
        result["tags"] = wanted
    if all_tags:
        dump = {}
        for key, value in raw.items():
            text = str(value)
            if "Binary data" in text:
                continue
            dump[key] = value if len(text) <= MAX_VALUE_CHARS else text[:MAX_VALUE_CHARS] + "…"
            if len(dump) >= MAX_ALL_TAGS:
                break
        result["all_tags"] = dump
        result["all_tags_truncated"] = len(raw) > len(dump)
    return result
