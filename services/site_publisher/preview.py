"""
Preview of the artist site with its drafts, served by art-rium itself.

The site builds with SITE_PREVIEW=1 (drafts included) and with
--base /preview/site/, which prefixes the assets Astro knows about (images,
fonts, CSS, scripts). Links the site writes itself (/works/…, /de/…, /media/…)
stay root-absolute, so they are rewritten here once after the build.

The page is the same as it would go live: same templates, image sizes,
colour trace, home page and archive with the draft in place. It is served
under art-rium's auth like every other page (see routers/site_preview.py),
so it also works through the tunnel.
"""
import asyncio
import logging
import os
import re
import shutil
from pathlib import Path

from core.config import settings
from services.site_publisher import publisher

logger = logging.getLogger(__name__)

PREFIX = "/preview/site/"
# Root-absolute URLs in these attributes get the prefix. Anything Astro has
# already prefixed (assets), and protocol-relative //host URLs, stay as they are.
_ATTR = re.compile(r'(\s(?:href|src|poster|data-peek|action)=")/(?!/|preview/site/)')
_SRCSET = re.compile(r'(\ssrcset=")([^"]*)(")')
# Folders whose changes mean the preview is out of date.
_WATCHED = ("src", "public", "astro.config.mjs")

_last_fingerprint: tuple | None = None


def preview_dir() -> Path:
    # Astro moves files out of the repo's .astro folder with a rename, so the
    # output has to be on the same drive as the site repository.
    return settings.storage_dir / "site_preview"


def _fingerprint() -> tuple:
    """Newest change time and file count under the site's sources."""
    newest, count = 0.0, 0
    root = settings.site_repo_dir
    for name in _WATCHED:
        path = root / name
        if path.is_file():
            newest, count = max(newest, path.stat().st_mtime), count + 1
            continue
        for directory, _, files in os.walk(path):
            for file in files:
                try:
                    newest = max(newest, os.stat(os.path.join(directory, file)).st_mtime)
                except OSError:
                    continue
                count += 1
    return newest, count


def _prefix_srcset(match: re.Match) -> str:
    entries = [entry.strip() for entry in match.group(2).split(",")]
    fixed = [
        PREFIX + entry[1:] if entry.startswith("/") and not entry.startswith(("//", PREFIX)) else entry
        for entry in entries
    ]
    return match.group(1) + ", ".join(fixed) + match.group(3)


def rewrite_html(html: str) -> str:
    html = _ATTR.sub(lambda m: m.group(1) + PREFIX, html)
    return _SRCSET.sub(_prefix_srcset, html)


def _rewrite_tree(root: Path) -> None:
    for page in root.rglob("*.html"):
        text = page.read_text(encoding="utf-8")
        new_text = rewrite_html(text)
        if new_text != text:
            page.write_text(new_text, encoding="utf-8", newline="\n")


def _build(target: Path) -> None:
    npm, npx = shutil.which("npm"), shutil.which("npx")
    if npm is None or npx is None:
        raise RuntimeError("npm and npx must be on PATH to build the preview")
    fresh = target.with_name(target.name + ".new")
    shutil.rmtree(fresh, ignore_errors=True)
    publisher._run_command([npm, "run", "palettes"])
    publisher._run_command(
        [npx, "astro", "build", "--base", PREFIX, "--outDir", str(fresh)],
        env={**os.environ, "SITE_PREVIEW": "1"},
    )
    _rewrite_tree(fresh)
    old = target.with_name(target.name + ".old")
    shutil.rmtree(old, ignore_errors=True)
    if target.exists():
        target.rename(old)
    fresh.rename(target)
    shutil.rmtree(old, ignore_errors=True)


async def build_preview(force: bool = False) -> bool:
    """Build the preview unless nothing changed since the last one.
    Returns True when it built. Shares the lock with deploys, because both
    builds use the site's .astro cache."""
    global _last_fingerprint
    async with publisher._deploy_lock:
        fingerprint = await asyncio.to_thread(_fingerprint)
        if not force and fingerprint == _last_fingerprint and preview_dir().is_dir():
            return False
        await asyncio.to_thread(_build, preview_dir())
        # Building rewrites src/data/palettes.json, so take the fingerprint after.
        _last_fingerprint = await asyncio.to_thread(_fingerprint)
        logger.info("Site preview built in %s", preview_dir())
        return True


def preview_urls(category: str, key: str) -> dict[str, str]:
    """Preview path per language for one post, e.g. {"en": "/preview/site/works/x/"}."""
    urls: dict[str, str] = {}
    for path in publisher._post_files(category, key):
        slug = publisher._frontmatter_value(path, "slug")
        if slug:
            lang = path.stem
            urls[lang] = publisher.public_url(category, lang, slug).replace(
                settings.site_base_url.rstrip("/") + "/", PREFIX, 1
            )
    return urls
