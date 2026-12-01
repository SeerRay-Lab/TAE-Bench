"""Pixel-exact image tools: zoom, ruler, color picker, pixel statistics."""

import functools
import math
from typing import Annotated, Literal

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pydantic import Field

from teb_tools.core.errors import ToolError, require
from teb_tools.core.images import check_point, load_image, parse_bbox
from teb_tools.core.registry import tool
from teb_tools.core.result import ReturnedImage, ToolResult
from teb_tools.core.workspace import output_path, relative

_FONT_PATHS = ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
               "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]


@functools.cache
def font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in _FONT_PATHS:
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _nice_step(span: float, target_lines: int = 10) -> int:
    raw = max(span / target_lines, 1)
    magnitude = 10 ** math.floor(math.log10(raw))
    for factor in (1, 2, 5, 10):
        if raw <= factor * magnitude:
            return int(factor * magnitude)
    return int(10 * magnitude)


# ----------------------------------------------------------------------------------------------- zoom
@tool("zoom", """
Crop a region of an image and enlarge it so you can inspect small details; the result image is shown to you.
Coordinates are pixels of the original image (origin top-left, x right, y down) unless normalized=true.
Omit bbox to view the whole image. grid=true overlays labelled gridlines in ORIGINAL image coordinates,
which helps you read exact positions for ruler/color_picker. The crop is also saved in the workspace.
""")
def zoom(
    path: Annotated[str, Field(description="Workspace image path")],
    bbox: Annotated[list[float] | None, Field(description="[left, top, right, bottom]; omit for whole image")] = None,
    normalized: Annotated[bool, Field(description="bbox values are fractions 0..1 of width/height")] = False,
    scale: Annotated[float | None, Field(gt=0, le=16, description="Enlargement factor; default fits long side to ~1024px (max 8x)")] = None,
    resample: Annotated[Literal["lanczos", "nearest"], Field(description="nearest keeps hard pixel edges")] = "lanczos",
    grid: Annotated[bool, Field(description="Overlay coordinate gridlines labelled in original pixels")] = False,
    out_path: Annotated[str | None, Field(description="Optional workspace path for the saved crop (.png)")] = None,
) -> ToolResult:
    loaded = load_image(path)
    width, height = loaded.info["width"], loaded.info["height"]
    left, top, right, bottom = parse_bbox(bbox, width, height, normalized)
    crop = loaded.image.crop((left, top, right, bottom))
    if scale is None:
        scale = min(8.0, max(1.0, 1024 / max(crop.size)))
    new_size = (max(1, round(crop.width * scale)), max(1, round(crop.height * scale)))
    require(new_size[0] * new_size[1] <= 64_000_000, "zoomed image would exceed 64 MP; use a smaller scale")
    method = Image.NEAREST if resample == "nearest" else Image.LANCZOS
    view = crop.resize(new_size, method) if new_size != crop.size else crop.copy()
    grid_step = None
    if grid:
        grid_step = _nice_step(max(right - left, bottom - top))
        draw = ImageDraw.Draw(view)
        label_font = font(max(11, min(22, int(new_size[0] / 60))))
        for gx in range(math.ceil(left / grid_step) * grid_step, right, grid_step):
            px = (gx - left) * scale
            draw.line([(px, 0), (px, new_size[1])], fill=(255, 0, 255), width=1)
            draw.text((px + 2, 2), str(gx), fill=(255, 0, 255), font=label_font, stroke_width=2, stroke_fill=(255, 255, 255))
        for gy in range(math.ceil(top / grid_step) * grid_step, bottom, grid_step):
            py = (gy - top) * scale
            draw.line([(0, py), (new_size[0], py)], fill=(0, 160, 255), width=1)
            draw.text((2, py + 2), str(gy), fill=(0, 160, 255), font=label_font, stroke_width=2, stroke_fill=(255, 255, 255))
    target = output_path(out_path, "zoom", ".png")
    view.save(target)
    return ToolResult(
        data={
            "source": relative(loaded.path), "source_size": [width, height],
            "bbox": [left, top, right, bottom], "crop_size": list(crop.size),
            "scale": round(scale, 6), "output_size": list(view.size), "saved_to": relative(target),
            "grid_step_px": grid_step,
            "coordinate_mapping": "original_x = left + output_x / scale; original_y = top + output_y / scale",
            "image_info": loaded.info,
        },
        images=[ReturnedImage(target, "zoom")],
    )


# ---------------------------------------------------------------------------------------------- ruler
def _gradient_magnitude(gray: np.ndarray) -> np.ndarray:
    from scipy import ndimage

    return np.hypot(ndimage.sobel(gray, axis=1), ndimage.sobel(gray, axis=0))


def _snap(points: list[list[float]], magnitude: np.ndarray, radius: int) -> list[list[int]]:
    height, width = magnitude.shape
    snapped = []
    for x, y in points:
        xi, yi = int(round(x)), int(round(y))
        x0, x1 = max(0, xi - radius), min(width, xi + radius + 1)
        y0, y1 = max(0, yi - radius), min(height, yi + radius + 1)
        window = magnitude[y0:y1, x0:x1]
        yy, xx = np.mgrid[y0:y1, x0:x1]
        # Strongest edge wins; distance breaks ties so flat regions keep the original point.
        score = window - 1e-6 * np.hypot(xx - x, yy - y)
        iy, ix = np.unravel_index(np.argmax(score), score.shape)
        snapped.append([int(xx[iy, ix]), int(yy[iy, ix])] if window.max() > 0 else [xi, yi])
    return snapped


def _scale_factor(units_per_px: float | None, reference_points: list[list[float]] | None,
                  reference_length: float | None) -> float | None:
    if units_per_px is not None:
        return units_per_px
    if reference_points is not None:
        require(len(reference_points) == 2 and reference_length, "reference needs 2 points and a length")
        (ax, ay), (bx, by) = reference_points
        pixels = math.hypot(bx - ax, by - ay)
        require(pixels > 0, "reference points must differ")
        return reference_length / pixels
    return None


@tool("ruler", """
Measure in an image (pixel coordinates: origin top-left, x right, y down).
ops:
- distance: length of a segment or polyline through `points`.
- angle: 2 points -> direction of the segment in degrees (0 = pointing right, +90 = pointing down in the image;
  also reported in the math convention with y up); 3 points [a, vertex, b] -> angle at the vertex (0..180).
- area: polygon area (shoelace) and perimeter.
- edges: sample intensity along the segment points[0]->points[1] and report where it crosses strong edges
  (useful to measure an object's exact extent).
snap_radius > 0 moves each point to the strongest edge within that many pixels. Real-world units: give
units_per_px, or reference_points (2 points of a known object) + reference_length. annotate=true returns an
image with the measurement drawn on it.
""")
def ruler(
    path: Annotated[str, Field(description="Workspace image path")],
    op: Annotated[Literal["distance", "angle", "area", "edges"], Field(description="Measurement")],
    points: Annotated[list[list[float]], Field(description="[[x, y], ...] in image pixels")],
    snap_radius: Annotated[int, Field(ge=0, le=50)] = 0,
    units_per_px: Annotated[float | None, Field(gt=0)] = None,
    reference_points: Annotated[list[list[float]] | None, Field(description="Two points spanning a known length")] = None,
    reference_length: Annotated[float | None, Field(gt=0)] = None,
    unit: Annotated[str, Field(description="Name of the real-world unit, e.g. 'cm'")] = "unit",
    edge_threshold: Annotated[float, Field(gt=0, description="edges: minimum intensity step (0-255)")] = 30,
    annotate: bool = False,
) -> ToolResult:
    loaded = load_image(path)
    width, height = loaded.info["width"], loaded.info["height"]
    require(all(len(p) == 2 for p in points), "each point must be [x, y]")
    for i, (x, y) in enumerate(points):
        check_point(x, y, width, height, f"points[{i}]")
    gray = np.asarray(loaded.image.convert("L"), dtype=np.float32)
    used = [list(map(float, p)) for p in points]
    data: dict = {"op": op, "image_size": [width, height], "points": used}
    if snap_radius:
        used = [list(map(float, p)) for p in _snap(points, _gradient_magnitude(gray), snap_radius)]
        data["snapped_points"] = used
    factor = _scale_factor(units_per_px, reference_points, reference_length)
    if factor is not None:
        data["units_per_px"] = factor
        data["unit"] = unit

    if op == "distance":
        require(len(used) >= 2, "distance needs at least 2 points")
        segments = [math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(used, used[1:])]
        data.update(length_px=sum(segments), segment_lengths_px=segments,
                    dx_px=used[-1][0] - used[0][0], dy_px=used[-1][1] - used[0][1])
        if factor is not None:
            data["length"] = sum(segments) * factor
    elif op == "angle":
        if len(used) == 2:
            (ax, ay), (bx, by) = used
            require((ax, ay) != (bx, by), "angle needs two distinct points")
            image_deg = math.degrees(math.atan2(by - ay, bx - ax))
            data.update(angle_deg_image=image_deg, angle_deg_math=-image_deg,
                        angle_from_horizontal_deg=abs(((image_deg + 90) % 180) - 90))
        elif len(used) == 3:
            (ax, ay), (vx, vy), (bx, by) = used
            v1, v2 = (ax - vx, ay - vy), (bx - vx, by - vy)
            norm = math.hypot(*v1) * math.hypot(*v2)
            require(norm > 0, "angle arms must have non-zero length")
            cosine = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / norm))
            data["vertex_angle_deg"] = math.degrees(math.acos(cosine))
        else:
            raise ToolError("INVALID_ARGS", "angle needs 2 or 3 points")
    elif op == "area":
        require(len(used) >= 3, "area needs at least 3 points")
        xs, ys = np.array([p[0] for p in used]), np.array([p[1] for p in used])
        area = 0.5 * abs(float(np.dot(xs, np.roll(ys, -1)) - np.dot(ys, np.roll(xs, -1))))
        closed = used + [used[0]]
        perimeter = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(closed, closed[1:]))
        data.update(area_px2=area, perimeter_px=perimeter)
        if factor is not None:
            data.update(area=area * factor ** 2, perimeter=perimeter * factor, area_unit=f"{unit}^2")
    elif op == "edges":
        require(len(used) == 2, "edges needs exactly 2 points")
        (ax, ay), (bx, by) = used
        length = math.hypot(bx - ax, by - ay)
        samples = max(2, int(math.ceil(length)) + 1)
        ts = np.linspace(0, 1, samples)
        from scipy import ndimage

        profile = ndimage.map_coordinates(gray, [ay + ts * (by - ay), ax + ts * (bx - ax)], order=1)
        steps = np.diff(profile)
        edges, i = [], 0
        while i < len(steps):
            if abs(steps[i]) >= edge_threshold:
                j = i
                while j + 1 < len(steps) and abs(steps[j + 1]) >= edge_threshold * 0.5 and np.sign(steps[j + 1]) == np.sign(steps[i]):
                    j += 1
                segment = np.abs(steps[i:j + 1])
                centre = i + float(np.dot(np.arange(len(segment)), segment) / segment.sum()) + 0.5
                t = centre / (samples - 1)
                edges.append({"distance_from_start_px": t * length,
                              "x": ax + t * (bx - ax), "y": ay + t * (by - ay),
                              "step": float(profile[j + 1] - profile[i]),
                              "direction": "dark_to_light" if steps[i] > 0 else "light_to_dark"})
                i = j + 1
            else:
                i += 1
        data.update(length_px=length, edge_count=len(edges), edges=edges[:200])
        if len(edges) >= 2:
            data["first_to_last_edge_px"] = edges[-1]["distance_from_start_px"] - edges[0]["distance_from_start_px"]
            if factor is not None:
                data["first_to_last_edge"] = data["first_to_last_edge_px"] * factor

    images = []
    if annotate:
        canvas = loaded.image.copy()
        draw = ImageDraw.Draw(canvas)
        stroke = max(2, round(max(width, height) / 400))
        shape = [tuple(p) for p in used]
        if op == "area":
            draw.polygon(shape, outline=(255, 0, 255), width=stroke)
        else:
            draw.line(shape, fill=(255, 0, 255), width=stroke, joint="curve")
        radius = stroke * 2
        for x, y in shape:
            draw.ellipse([x - radius, y - radius, x + radius, y + radius], outline=(0, 255, 255), width=stroke)
        for edge in data.get("edges", [])[:50]:
            draw.ellipse([edge["x"] - radius, edge["y"] - radius, edge["x"] + radius, edge["y"] + radius], fill=(255, 255, 0))
        target = output_path(None, "ruler", ".png")
        canvas.save(target)
        data["annotated_image"] = relative(target)
        images.append(ReturnedImage(target, "ruler"))
    return ToolResult(data=data, images=images)


# ------------------------------------------------------------------------------------- color utilities
def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """rgb: (..., 3) in 0..255 sRGB -> CIE L*a*b* (D65)."""
    c = rgb.astype(np.float64) / 255.0
    linear = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    matrix = np.array([[0.4124564, 0.3575761, 0.1804375],
                       [0.2126729, 0.7151522, 0.0721750],
                       [0.0193339, 0.1191920, 0.9503041]])
    xyz = linear @ matrix.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1)


def relative_luminance(rgb: np.ndarray) -> np.ndarray:
    c = rgb.astype(np.float64) / 255.0
    linear = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return linear @ np.array([0.2126, 0.7152, 0.0722])


def rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    """(..., 3) 0..255 -> hue degrees 0..360, saturation 0..1, value 0..1."""
    c = rgb.astype(np.float64) / 255.0
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    maxc, minc = c.max(axis=-1), c.min(axis=-1)
    delta = maxc - minc
    safe = np.where(delta == 0, 1, delta)
    hue = np.select([maxc == r, maxc == g], [((g - b) / safe) % 6, (b - r) / safe + 2], (r - g) / safe + 4) * 60
    hue = np.where(delta == 0, 0, hue)
    saturation = np.where(maxc == 0, 0, delta / np.where(maxc == 0, 1, maxc))
    return np.stack([hue, saturation, maxc], axis=-1)


@functools.cache
def _css_palette() -> tuple[list[str], np.ndarray]:
    import webcolors

    names = sorted(set(webcolors.names("css3")))
    rgb = np.array([list(webcolors.name_to_rgb(n, spec="css3")) for n in names], dtype=np.float64)
    return names, srgb_to_lab(rgb)


def nearest_css_name(rgb: np.ndarray) -> tuple[str, float]:
    names, labs = _css_palette()
    distances = np.linalg.norm(labs - srgb_to_lab(rgb), axis=1)
    index = int(np.argmin(distances))
    return names[index], float(distances[index])


def hex_of(rgb) -> str:
    return "#" + "".join(f"{int(round(v)):02X}" for v in rgb)


def parse_hex(value: str) -> np.ndarray:
    text = value.strip().lstrip("#")
    if len(text) == 3:
        text = "".join(ch * 2 for ch in text)
    if len(text) != 6:
        raise ToolError("INVALID_ARGS", f"invalid hex color {value}")
    try:
        return np.array([int(text[i:i + 2], 16) for i in (0, 2, 4)], dtype=np.float64)
    except ValueError as exc:
        raise ToolError("INVALID_ARGS", f"invalid hex color {value}") from exc


# ------------------------------------------------------------------------------------- color_picker
@tool("color_picker", """
Read exact colors at pixel positions (origin top-left). For each point returns RGB, HEX, HSV, CIE Lab, alpha,
and the nearest CSS color name with its ΔE distance. radius > 0 aggregates a (2r+1)x(2r+1) window
(mean or median) and reports the spread, which is more robust on noisy/JPEG images.
""")
def color_picker(
    path: Annotated[str, Field(description="Workspace image path")],
    points: Annotated[list[list[float]], Field(description="[[x, y], ...] up to 50 points")],
    radius: Annotated[int, Field(ge=0, le=50)] = 0,
    stat: Annotated[Literal["mean", "median"], Field(description="Window aggregation when radius > 0")] = "median",
) -> dict:
    require(1 <= len(points) <= 50, "give between 1 and 50 points")
    loaded = load_image(path, keep_alpha=True)
    rgba = np.asarray(loaded.image, dtype=np.float64)
    height, width = rgba.shape[:2]
    samples = []
    for i, point in enumerate(points):
        require(len(point) == 2, "each point must be [x, y]")
        x, y = point
        check_point(x, y, width, height, f"points[{i}]")
        xi, yi = int(x), int(y)
        window = rgba[max(0, yi - radius):yi + radius + 1, max(0, xi - radius):xi + radius + 1].reshape(-1, 4)
        value = np.median(window, axis=0) if stat == "median" and radius else window.mean(axis=0)
        rgb = value[:3]
        name, delta_e = nearest_css_name(rgb)
        hsv = rgb_to_hsv(rgb)
        lab = srgb_to_lab(rgb)
        sample = {
            "x": xi, "y": yi,
            "rgb": [int(round(v)) for v in rgb] if radius == 0 else [round(float(v), 2) for v in rgb],
            "hex": hex_of(rgb),
            "alpha": int(round(value[3])),
            "hsv": {"h_deg": round(float(hsv[0]), 2), "s_pct": round(float(hsv[1]) * 100, 2), "v_pct": round(float(hsv[2]) * 100, 2)},
            "lab": [round(float(v), 3) for v in lab],
            "nearest_css_name": name, "nearest_css_delta_e": round(delta_e, 3),
        }
        if radius:
            sample["window_pixels"] = int(window.shape[0])
            sample["window_std_rgb"] = [round(float(v), 3) for v in window[:, :3].std(axis=0)]
        samples.append(sample)
    return {"path": relative(loaded.path), "image_size": [width, height], "radius": radius,
            "samples": samples, "image_info": loaded.info}


# ------------------------------------------------------------------------------------- pixel_stats
_HUE_BUCKETS = [("red", 345, 15), ("orange", 15, 45), ("yellow", 45, 70), ("green", 70, 165),
                ("cyan", 165, 195), ("blue", 195, 255), ("purple", 255, 290), ("pink_magenta", 290, 345)]
_ACHROMATIC = {"black": "value < 0.20", "white": "saturation < 0.15 and value > 0.85",
               "gray": "saturation < 0.15 (otherwise)"}


def _kmeans(pixels: np.ndarray, k: int, seed: int = 0, iterations: int = 25) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    lab = srgb_to_lab(pixels)
    # k-means++ initialisation in Lab space for perceptually meaningful clusters.
    centres = [lab[rng.integers(len(lab))]]
    for _ in range(1, k):
        dist = np.min(np.linalg.norm(lab[:, None, :] - np.array(centres)[None], axis=2) ** 2, axis=1)
        if dist.sum() == 0:
            break
        centres.append(lab[rng.choice(len(lab), p=dist / dist.sum())])
    centres = np.array(centres)
    for _ in range(iterations):
        labels = np.argmin(np.linalg.norm(lab[:, None, :] - centres[None], axis=2), axis=1)
        updated = np.array([lab[labels == j].mean(axis=0) if np.any(labels == j) else centres[j] for j in range(len(centres))])
        if np.allclose(updated, centres, atol=1e-3):
            break
        centres = updated
    labels = np.argmin(np.linalg.norm(lab[:, None, :] - centres[None], axis=2), axis=1)
    return labels, np.array([pixels[labels == j].mean(axis=0) if np.any(labels == j) else [0, 0, 0] for j in range(len(centres))])


@tool("pixel_stats", """
Exact pixel statistics for an image or a region: mean/median/std RGB, brightness (Rec.601 luma 0-255 and
WCAG relative luminance 0-1), RMS contrast, saturation, optional histogram, dominant colors (k-means in Lab,
with pixel share), share of pixels per named hue bucket (red/orange/yellow/green/cyan/blue/purple/pink,
black/white/gray; thresholds reported), and share of pixels within ΔE of given target colors.
""")
def pixel_stats(
    path: Annotated[str, Field(description="Workspace image path")],
    bbox: Annotated[list[float] | None, Field(description="[left, top, right, bottom]; omit for whole image")] = None,
    dominant_colors: Annotated[int, Field(ge=0, le=12, description="Number of k-means colors (0 = skip)")] = 5,
    named_color_shares: bool = True,
    target_colors: Annotated[list[str] | None, Field(description="HEX colors to measure, e.g. ['#FF0000']")] = None,
    target_tolerance_delta_e: Annotated[float, Field(gt=0, le=100)] = 10.0,
    histogram_bins: Annotated[int, Field(ge=0, le=256, description="Per-channel histogram bins (0 = skip)")] = 0,
) -> dict:
    loaded = load_image(path)
    width, height = loaded.info["width"], loaded.info["height"]
    left, top, right, bottom = parse_bbox(bbox, width, height)
    pixels = np.asarray(loaded.image.crop((left, top, right, bottom)), dtype=np.float64).reshape(-1, 3)
    count = len(pixels)
    luma = pixels @ np.array([0.299, 0.587, 0.114])
    hsv = rgb_to_hsv(pixels)
    result: dict = {
        "path": relative(loaded.path), "image_size": [width, height], "bbox": [left, top, right, bottom],
        "pixel_count": count,
        "mean_rgb": [round(float(v), 4) for v in pixels.mean(axis=0)],
        "median_rgb": [float(v) for v in np.median(pixels, axis=0)],
        "std_rgb": [round(float(v), 4) for v in pixels.std(axis=0)],
        "min_rgb": [int(v) for v in pixels.min(axis=0)], "max_rgb": [int(v) for v in pixels.max(axis=0)],
        "mean_brightness_luma601": round(float(luma.mean()), 4),
        "median_brightness_luma601": round(float(np.median(luma)), 4),
        "mean_relative_luminance": round(float(relative_luminance(pixels).mean()), 6),
        "rms_contrast": round(float(luma.std()), 4),
        "mean_saturation": round(float(hsv[:, 1].mean()), 6),
    }
    # Statistics that need pairwise work run on a deterministic subsample of at most 100k pixels.
    rng = np.random.default_rng(0)
    sample = pixels if count <= 100_000 else pixels[rng.choice(count, 100_000, replace=False)]
    result["sampled_pixels_for_clusters"] = int(len(sample))

    if dominant_colors:
        k = min(dominant_colors, len(np.unique(sample, axis=0)))
        labels, centres = _kmeans(sample, k)
        shares = np.bincount(labels, minlength=len(centres)) / len(labels)
        order = np.argsort(-shares)
        result["dominant_colors"] = [
            {"hex": hex_of(centres[j]), "rgb": [int(round(v)) for v in centres[j]], "share": round(float(shares[j]), 6),
             "nearest_css_name": nearest_css_name(centres[j])[0]} for j in order if shares[j] > 0]
    if named_color_shares:
        hue, sat, val = hsv[:, 0], hsv[:, 1], hsv[:, 2]
        black = val < 0.20
        white = ~black & (sat < 0.15) & (val > 0.85)
        gray = ~black & ~white & (sat < 0.15)
        chromatic = ~(black | white | gray)
        shares = {"black": black.mean(), "white": white.mean(), "gray": gray.mean()}
        for name, lo, hi in _HUE_BUCKETS:
            in_bucket = (hue >= lo) | (hue < hi) if lo > hi else (hue >= lo) & (hue < hi)
            shares[name] = (chromatic & in_bucket).mean()
        result["named_color_shares"] = {k: round(float(v), 6) for k, v in shares.items()}
        result["named_color_definitions"] = {**_ACHROMATIC, **{n: f"hue {lo}-{hi} deg, not achromatic" for n, lo, hi in _HUE_BUCKETS}}
    if target_colors:
        lab = srgb_to_lab(pixels)
        result["target_color_shares"] = []
        for value in target_colors[:20]:
            target = srgb_to_lab(parse_hex(value))
            share = float((np.linalg.norm(lab - target, axis=1) <= target_tolerance_delta_e).mean())
            result["target_color_shares"].append({"hex": value.upper(), "share": round(share, 6),
                                                   "tolerance_delta_e76": target_tolerance_delta_e})
    if histogram_bins:
        result["histogram"] = {
            "bins": histogram_bins,
            **{ch: np.histogram(pixels[:, i], bins=histogram_bins, range=(0, 256))[0].tolist() for i, ch in enumerate("rgb")},
        }
    return result
