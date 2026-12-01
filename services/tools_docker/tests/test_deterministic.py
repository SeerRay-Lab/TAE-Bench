"""Fast in-process tests for the deterministic building blocks (no network, no models)."""

import math

import numpy as np
import pytest
from PIL import Image

from teb_tools.core import config
from teb_tools.core.errors import ToolError
from teb_tools.core.workspace import resolve_path


@pytest.fixture(autouse=True)
def workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WORKSPACE", tmp_path)
    return tmp_path


def test_path_sandbox(workspace):
    (workspace / "a.txt").write_text("x")
    assert resolve_path("a.txt") == workspace / "a.txt"
    with pytest.raises(ToolError) as err:
        resolve_path("../etc/passwd")
    assert err.value.code == "PATH_OUTSIDE_WORKSPACE"
    (workspace / "link").symlink_to("/etc/passwd")
    with pytest.raises(ToolError) as err:
        resolve_path("link")
    assert err.value.code == "PATH_OUTSIDE_WORKSPACE"


def test_calculator_validation_blocks_attributes():
    from teb_tools.tools.calculator import validate

    for bad in ["().__class__", "open('x')", "[x for x in (1,)]", "lambda: 1", "'a' * 3"]:
        with pytest.raises(ToolError):
            validate(bad)
    assert validate("2^10") == "2**10"


def test_calculator_exact():
    from teb_tools.tools.calculator import calculator

    assert calculator("1/3 + 1/6")["exact"] == "1/2"
    assert calculator("log(8, 2)")["value"] == 3
    assert calculator("round(-2.5)")["exact"] == "-3"


def test_datetime_ambiguous_fold():
    from teb_tools.tools.datetime_calc import datetime_calc

    early = datetime_calc(op="convert", datetime_value="2026-11-01T01:30", from_tz="America/New_York", to_tz="UTC")
    late = datetime_calc(op="convert", datetime_value="2026-11-01T01:30", from_tz="America/New_York", to_tz="UTC",
                         ambiguous="later")
    assert early["output"]["datetime"] == "2026-11-01T05:30:00+00:00"
    assert late["output"]["datetime"] == "2026-11-01T06:30:00+00:00"


def test_datetime_business_days_add():
    from teb_tools.tools.datetime_calc import datetime_calc

    result = datetime_calc(op="add", datetime_value="2026-12-24", business_days=2, country="AU", subdivision="WA")
    # Fri 25th Christmas, weekend, Mon 28th Boxing Day (observed) -> Tue 29th is day 1, Wed 30th day 2.
    assert result["datetime"].startswith("2026-12-30")


def test_unit_chinese_units():
    from teb_tools.tools.units import unit_convert

    assert unit_convert(2, "jin", "kg")["result"] == pytest.approx(1.0)
    assert unit_convert(1, "zhang", "chi")["result"] == pytest.approx(10.0)


def test_hash_codec():
    from teb_tools.tools.hash_codec import hash_codec

    assert hash_codec("crc32", text="hello")["digest"] == "3610a686"
    assert hash_codec("base64_decode", text="aGk", url_safe=True)["text"] == "hi"
    assert hash_codec("url_decode", text="%E4%BD%A0%E5%A5%BD")["output"] == "你好"
    with pytest.raises(ToolError):
        hash_codec("hex_decode", text="zz")


def test_text_stats_positions():
    from teb_tools.tools.text_stats import text_stats

    result = text_stats("count_substring", text="ab\ncab", query="ab")
    assert [(p["line"], p["column"]) for p in result["positions"]] == [(1, 1), (2, 2)]
    counts = text_stats("count", text="你好，world 42")
    assert counts["cjk_chars"] == 2 and counts["latin_words"] == 1 and counts["digits"] == 2


def test_pixel_stats_and_ruler(workspace):
    from teb_tools.tools.vision_measure import pixel_stats, ruler

    image = Image.new("RGB", (100, 50), (255, 255, 255))
    image.paste((0, 0, 0), (20, 10, 70, 40))
    image.save(workspace / "box.png")
    stats = pixel_stats("box.png", dominant_colors=2)
    assert stats["named_color_shares"]["black"] == pytest.approx(50 * 30 / 5000)
    edges = ruler("box.png", "edges", [[0, 25], [99, 25]]).data
    assert edges["first_to_last_edge_px"] == pytest.approx(50, abs=1)
    angle = ruler("box.png", "angle", [[0, 0], [0, 10]]).data
    assert angle["angle_deg_image"] == pytest.approx(90.0)


def test_exif_orientation_applied(workspace):
    from teb_tools.core.images import load_image

    image = Image.new("RGB", (40, 20), (0, 0, 0))
    exif = Image.Exif()
    exif[0x0112] = 6
    image.save(workspace / "rot.jpg", exif=exif)
    loaded = load_image("rot.jpg")
    assert (loaded.info["width"], loaded.info["height"]) == (20, 40)


def test_coordinate_roundtrip():
    from teb_tools.tools.poi import gcj02_to_wgs84, haversine_m, wgs84_to_gcj02

    lon, lat = 121.4737, 31.2304
    glon, glat = wgs84_to_gcj02(lon, lat)
    assert 300 < haversine_m(lon, lat, glon, glat) < 800
    back = gcj02_to_wgs84(glon, glat)
    assert haversine_m(lon, lat, *back) < 0.5
    assert wgs84_to_gcj02(151.2, -33.8) == (151.2, -33.8)


def test_lab_conversion_reference():
    from teb_tools.tools.vision_measure import srgb_to_lab

    lab = srgb_to_lab(np.array([255.0, 0.0, 0.0]))
    assert lab == pytest.approx([53.24, 80.09, 67.20], abs=0.05)
    assert math.isclose(srgb_to_lab(np.array([255.0, 255.0, 255.0]))[0], 100, abs_tol=1e-4)
