"""The Instagram upload preset sizes by width, the other presets by longest edge.

Instagram's canvas is 1080 px wide in every shape. The preset used to cap the
longest edge at 1080, which sent a 4:5 post as 864×1080 for Instagram to
upscale — every post goes through the Pi path, which uses this preset.
"""
import asyncio
import io

import pytest
from PIL import Image

from core.imaging import _flatten_and_resize, prepare_for_upload


def _size_after_upload(tmp_path, size):
    src = tmp_path / "src.png"
    Image.new("RGB", size, (120, 80, 60)).save(src)
    body, name = asyncio.run(prepare_for_upload(src))
    out = Image.open(io.BytesIO(body))
    assert out.format == "JPEG" and name == "src.jpg"
    return out.size


@pytest.mark.parametrize("src,expected", [
    ((2160, 2700), (1080, 1350)),   # 4:5 portrait — the case that went out at 864×1080
    ((3000, 3000), (1080, 1080)),   # square
    ((2292, 1200), (1080, 565)),    # 1.91:1 landscape
    ((1440, 2560), (1080, 1920)),   # 9:16 story
    ((800, 1000), (800, 1000)),     # smaller than the canvas: never upscaled
    ((1000, 4000), (480, 1920)),    # absurdly tall: the height guard holds
])
def test_instagram_upload_is_1080_wide(tmp_path, src, expected):
    assert _size_after_upload(tmp_path, src) == expected


@pytest.mark.parametrize("src,max_edge,expected", [
    ((2160, 2700), 1080, (864, 1080)),
    ((3000, 1500), 1080, (1080, 540)),
    ((500, 400), 1080, (500, 400)),
])
def test_other_presets_still_cap_the_longest_edge(tmp_path, src, max_edge, expected):
    path = tmp_path / "src.png"
    Image.new("RGB", src).save(path)
    assert _flatten_and_resize(path, max_edge).size == expected
