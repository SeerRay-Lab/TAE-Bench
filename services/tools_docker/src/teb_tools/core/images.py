"""Consistent image loading for every vision tool.

All coordinates exposed by TAE-Bench tools are in the *displayed* orientation (EXIF orientation applied),
origin top-left, x to the right, y downward, unit = pixel of the full-resolution image.
"""

import io
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageCms, ImageOps, UnidentifiedImageError

from teb_tools.core.errors import ToolError
from teb_tools.core.workspace import resolve_path

Image.MAX_IMAGE_PIXELS = 200_000_000  # refuse decompression bombs beyond ~200 MP

_SRGB = ImageCms.createProfile("sRGB")


@dataclass
class LoadedImage:
    image: Image.Image  # RGB (or RGBA when keep_alpha=True)
    path: Path
    info: dict


def load_image(user_path: str, keep_alpha: bool = False) -> LoadedImage:
    path = resolve_path(user_path)
    try:
        im = Image.open(path)
        im.load()
    except UnidentifiedImageError as exc:
        raise ToolError("UNSUPPORTED_FORMAT", f"not a readable image: {user_path}") from exc
    except Image.DecompressionBombError as exc:
        raise ToolError("INVALID_ARGS", f"image too large: {exc}") from exc

    info: dict = {"format": im.format, "file_mode": im.mode, "raw_size": list(im.size)}
    orientation = im.getexif().get(0x0112, 1)
    if orientation != 1:
        im = ImageOps.exif_transpose(im)
        info["exif_orientation_applied"] = orientation

    icc = im.info.get("icc_profile")
    if icc and im.mode in ("RGB", "RGBA"):
        try:
            src = ImageCms.ImageCmsProfile(io.BytesIO(icc))
            im = ImageCms.profileToProfile(im, src, _SRGB, outputMode=im.mode)
            info["icc_converted_to_srgb"] = True
        except (ImageCms.PyCMSError, OSError):
            info["icc_converted_to_srgb"] = False

    has_alpha = im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info)
    info["has_alpha"] = has_alpha
    if keep_alpha:
        im = im.convert("RGBA")
    elif has_alpha:
        rgba = im.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        im = Image.alpha_composite(background, rgba).convert("RGB")
        info["alpha_composited_on"] = "white"
    else:
        im = im.convert("RGB")

    info["width"], info["height"] = im.size
    return LoadedImage(image=im, path=path, info=info)


def check_point(x: float, y: float, width: int, height: int, name: str = "point") -> None:
    if not (0 <= x < width and 0 <= y < height):
        raise ToolError("INVALID_ARGS", f"{name} ({x}, {y}) outside image of size {width}x{height}")


def parse_bbox(bbox: list[float] | None, width: int, height: int, normalized: bool = False) -> tuple[int, int, int, int]:
    """bbox = [left, top, right, bottom]; right/bottom exclusive. None means the whole image."""
    if bbox is None:
        return 0, 0, width, height
    if len(bbox) != 4:
        raise ToolError("INVALID_ARGS", "bbox must be [left, top, right, bottom]")
    left, top, right, bottom = bbox
    if normalized:
        if not all(0 <= v <= 1 for v in bbox):
            raise ToolError("INVALID_ARGS", "normalized bbox values must be within [0, 1]")
        left, right = left * width, right * width
        top, bottom = top * height, bottom * height
    left, top = max(0, int(round(left))), max(0, int(round(top)))
    right, bottom = min(width, int(round(right))), min(height, int(round(bottom)))
    if right <= left or bottom <= top:
        raise ToolError("INVALID_ARGS", f"empty bbox after clipping to {width}x{height}: {bbox}")
    return left, top, right, bottom
