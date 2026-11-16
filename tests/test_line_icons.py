"""The shared line-icon sprite covers every tool, and the icon.svg files match it."""
import importlib.util
import xml.dom.minidom
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("line_icons", ROOT / "scripts" / "line_icons.py")
line_icons = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(line_icons)


def test_sprite_is_well_formed_xml():
    # A "--" inside an XML comment once made the whole sprite invalid, and every
    # <use> silently drew nothing.
    xml.dom.minidom.parse(str(line_icons.SPRITE))


def test_every_tool_and_the_hub_have_a_symbol():
    syms = line_icons.symbols(line_icons.SPRITE.read_text(encoding="utf-8"))
    missing = [name for name in line_icons.targets().values() if name not in syms]
    assert not missing


def test_icon_files_are_up_to_date():
    assert line_icons.main(["--check"]) == 0


def test_sprite_colours_are_inline_not_a_style_element():
    # WebKit/Safari ignores a <style> element inside an external sprite: with
    # the colours there, every icon drew nothing on the iPhone (Chrome was fine).
    sprite = line_icons.SPRITE.read_text(encoding="utf-8")
    assert "<style" not in sprite
    assert "class=" not in sprite
