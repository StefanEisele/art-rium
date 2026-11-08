"""
Markdown renderers for the static artist site, the successor of the Gutenberg
renderers in services/wordpress/. Pure string-in/string-out, no DB or network.

The LLM's slot prose is plain text, so everything it wrote is escaped here.
Only the structure added here (headings, links, images) is real Markdown.

The site's rehype plugin gives two shapes their layout:
  - a paragraph holding only images becomes a row of images (one image: a figure)
  - a paragraph holding only a YouTube link becomes a click-to-load video
"""
import json
import logging
import re
from dataclasses import dataclass
from typing import Any

from core.config import settings
from core.models import Video
from services.wordpress.gutenberg import (
    _METADATA_LABELS,
    _SINGULART_CAPTION,
    _split_for_galleries,
    _video_placeholder_index,
)
from services.wordpress.renderers import _HEADINGS

logger = logging.getLogger(__name__)

_PARENT_TOKEN = "[PARENT_SERIES]"

_FOOTER = {
    "en": "Follow the development of this and other series on {insta} or explore further work at {site}",
    "de": "Folgen Sie der Entwicklung dieser und anderer Serien auf {insta} oder entdecken Sie weitere Arbeiten auf {site}",
}

_INLINE_SPECIAL = re.compile(r"([\\`*_\[\]<>&~])")


@dataclass(frozen=True)
class Picture:
    """An image already copied into the post's images/ folder."""

    filename: str
    alt: str


def _escape_inline(text: str) -> str:
    return _INLINE_SPECIAL.sub(r"\\\1", text)


def _guard_block_start(text: str) -> str:
    """Keep a line from being read as a heading, list item or numbered list."""
    if re.match(r"(#{1,6}|[-+])\s", text):
        return "\\" + text
    return re.sub(r"^(\d+)([.)]\s)", r"\1\\\2", text)


def escape_md(text: str) -> str:
    """Plain text to Markdown: one line, nothing in it read as markup."""
    return _guard_block_start(_escape_inline(" ".join((text or "").split())))


def _url(url: str) -> str:
    """A link target in angle brackets, which allows spaces and parentheses."""
    return "<" + (url or "").strip().replace("<", "%3C").replace(">", "%3E") + ">"


def link(label: str, url: str) -> str:
    return f"[{_escape_inline(' '.join(label.split()))}]({_url(url)})"


def prose(text: str, parent_series: dict[str, str] | None = None) -> str:
    """Escape one paragraph and turn the [PARENT_SERIES] token into a link."""
    flat = " ".join((text or "").split())
    if not parent_series or _PARENT_TOKEN not in flat:
        return escape_md(flat)
    anchor = link(parent_series["name"], parent_series["url"])
    return _guard_block_start(anchor.join(_escape_inline(part) for part in flat.split(_PARENT_TOKEN)))


def gallery(pictures: list[Picture]) -> str:
    """Images on consecutive lines stay in one paragraph, which the site lays out as a row."""
    return "\n".join(_image(p) for p in pictures)


def _image(picture: Picture) -> str:
    # The site's image lookup stops at the first closing bracket, so the alt text holds none.
    alt = " ".join(re.sub(r"[\[\]]", "", picture.alt or "").split())
    return f"![{alt}](./images/{picture.filename})"


def code_block(language: str, code: str, caption: str = "") -> str:
    longest_run = max((len(run) for run in re.findall(r"`+", code)), default=0)
    fence = "`" * max(3, longest_run + 1)
    info = re.sub(r"[^\w+-]", "", language or "")
    block = f"{fence}{info}\n{code.rstrip()}\n{fence}"
    return f"{block}\n\n*{escape_md(caption)}*" if caption else block


def ordered_list(items: list[str]) -> str:
    return "\n".join(f"{i}. {_escape_inline(' '.join(item.split()))}" for i, item in enumerate(items, 1))


def metadata_list(metadata: dict[str, str], lang: str, singulart_url: str | None) -> str:
    lines: list[str] = []
    for key in ("year", "medium", "dimensions", "edition", "status"):
        value = (metadata.get(key) or "").strip()
        if value:
            lines.append(f"- **{_METADATA_LABELS[key][lang]}:** {_escape_inline(' '.join(value.split()))}")
    if singulart_url:
        lines.append(f"- {link(_SINGULART_CAPTION[lang] + ' →', singulart_url)}")
    return "\n".join(lines)


def footer(lang: str) -> str:
    site_label = re.sub(r"^https?://", "", settings.artist_website_url or "").rstrip("/")
    return "*" + _FOOTER[lang].format(
        insta=link("Instagram", settings.artist_instagram_url),
        site=link(site_label, settings.artist_website_url),
    ) + "*"


class _Body:
    """Collects Markdown blocks and places the videos the model asked for."""

    def __init__(self, videos: list[Video] | None) -> None:
        self._blocks: list[str] = []
        self._videos = videos or []
        self._placed: set[int] = set()

    def raw(self, block: str) -> None:
        if block:
            self._blocks.append(block)

    def heading(self, text: str, level: int = 2) -> None:
        self.raw(f"{'#' * level} {escape_md(text)}")

    def paragraph(
        self,
        text: str,
        *,
        parent_series: dict[str, str] | None = None,
        italic: bool = False,
    ) -> None:
        index = _video_placeholder_index(text)
        if index is not None:
            self._place_video(index)
            return
        rendered = prose(text, parent_series)
        self.raw(f"*{rendered}*" if italic and rendered else rendered)

    def _place_video(self, index: int) -> None:
        # A token without a usable video is dropped, so it never shows up on the page.
        if 1 <= index <= len(self._videos) and self._videos[index - 1].youtube_url:
            self._placed.add(index)
            self.raw(self._videos[index - 1].youtube_url)
        else:
            logger.warning("Dropping [VIDEO_%d]: no matching video with a YouTube URL", index)

    def finish(self, lang: str, metadata: str = "") -> str:
        for i, video in enumerate(self._videos, 1):
            if i not in self._placed and video.youtube_url:
                self.raw(video.youtube_url)
        if metadata:
            self.raw("---")
            self.raw(metadata)
        self.raw("---")
        self.raw(footer(lang))
        return "\n\n".join(self._blocks) + "\n"


def render_essay(
    slots: dict,
    lang: str,
    pictures: list[Picture],
    videos: list[Video] | None = None,
) -> str:
    body = _Body(videos)
    for paragraph in slots["intro"]:
        body.paragraph(paragraph)

    first, second = _split_for_galleries(pictures)
    body.raw(gallery(first))

    movements = slots["movements"]
    for i, movement in enumerate(movements):
        body.heading(movement["heading"])
        for paragraph in movement["body"]:
            body.paragraph(paragraph)
        # The second row goes mid-text, so image-heavy essays are not a wall of text.
        if second and i == max(0, len(movements) // 2 - 1):
            body.raw(gallery(second))
            second = []

    body.raw(gallery(second))
    if slots.get("closing"):
        body.paragraph(slots["closing"])
    return body.finish(lang)


def render_work(
    slots: dict,
    lang: str,
    pictures: list[Picture],
    singulart_links: list[dict] | None,
    parent_series: dict[str, str] | None,
    videos: list[Video] | None = None,
) -> str:
    body = _Body(videos)
    body.paragraph(slots["opening_line"], italic=True)
    for paragraph in slots["body"]:
        body.paragraph(paragraph)

    # The site shows no separate cover on work pages, so a single image goes into the text.
    first, second = _split_for_galleries(pictures) if len(pictures) > 1 else (pictures, [])
    body.raw(gallery(first))

    if singulart_links and slots.get("available_works_intro"):
        body.heading(_HEADINGS["available_works"][lang])
        body.paragraph(slots["available_works_intro"])
        for item in singulart_links:
            body.heading(item.get("title") or "", level=3)
            # A text link: a remote thumbnail would contact Singulart on every page view.
            body.raw(link(_SINGULART_CAPTION[lang], item["url"]))

    if parent_series and slots.get("larger_practice"):
        body.heading(_HEADINGS["larger_practice"][lang])
        for paragraph in slots["larger_practice"]:
            body.paragraph(paragraph, parent_series=parent_series)

    body.raw(gallery(second))

    singulart_url = singulart_links[0]["url"] if singulart_links else None
    return body.finish(lang, metadata_list(slots.get("metadata") or {}, lang, singulart_url))


def render_lab(
    slots: dict,
    lang: str,
    pictures: list[Picture],
    videos: list[Video] | None = None,
) -> str:
    body = _Body(videos)
    body.heading(_HEADINGS["problem"][lang])
    body.paragraph(slots["problem"])

    body.heading(_HEADINGS["approach"][lang])
    for paragraph in re.split(r"\n\s*\n", slots["solution_intro"].strip()):
        if paragraph.strip():
            body.paragraph(paragraph)

    if slots.get("tool_stack"):
        stack = ", ".join(_escape_inline(tool) for tool in slots["tool_stack"])
        body.raw(f"**{_HEADINGS['tool_stack'][lang]}:** {stack}")
    if slots.get("hardware_context"):
        body.paragraph(slots["hardware_context"], italic=True)

    first, _second = _split_for_galleries(pictures)
    body.raw(gallery(first))

    body.heading(_HEADINGS["steps"][lang])
    body.raw(ordered_list(slots.get("steps") or []))
    for block in slots.get("code_blocks") or []:
        body.raw(code_block(block["language"], block["code"], block.get("caption", "")))

    if slots.get("result"):
        body.heading(_HEADINGS["result"][lang])
        body.paragraph(slots["result"])
    if slots.get("why_it_matters"):
        body.heading(_HEADINGS["why"][lang])
        body.paragraph(slots["why_it_matters"])
    return body.finish(lang)


def frontmatter(fields: dict[str, Any]) -> str:
    """YAML frontmatter. Strings as JSON, which is valid YAML and safe for any text."""
    lines = ["---"]
    for key, value in fields.items():
        if value is None or value == "" or value == []:
            continue
        if isinstance(value, bool):
            lines.append(f"{key}: {'true' if value else 'false'}")
        elif isinstance(value, list):
            lines.append(f"{key}:")
            lines.extend(f"  - {json.dumps(str(item), ensure_ascii=False)}" for item in value)
        else:
            lines.append(f"{key}: {json.dumps(str(value), ensure_ascii=False)}")
    lines.append("---")
    return "\n".join(lines) + "\n\n"
