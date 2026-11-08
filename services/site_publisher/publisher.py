"""
Publishes generated articles to the static artist site.

A post is a folder in the site's repository:
  src/content/posts/<essays|works|lab>/<key>/{en,de}.md + images/

Every article is written as a draft first, which the site leaves out of its
build. Publishing flips the flag, builds and deploys. If that fails the flag
goes back, so a failed publish never leaves a post marked as live.
"""
import asyncio
import logging
import re
import shutil
import subprocess
import uuid
from datetime import date
from pathlib import Path
from typing import Any

from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession

from core.config import settings
from core.imaging import prepare_for_vlm
from core.models import Article, Image, Video
from services.image.rendition import resolve_image_path
from services.ollama.analysis import analyze_image
from services.ollama.articles import write_modal_article
from services.site_publisher.markdown import (
    Picture,
    frontmatter,
    render_essay,
    render_lab,
    render_work,
)
from services.wordpress.orchestrator import (
    _encode_for_vlm,
    _extract_video_frame_samples,
    _meta_hints_for,
    _slugify,
    _video_descriptions_for_prompt,
)
from services.wordpress.renderers import _flatten_modal_body_for_search

logger = logging.getLogger(__name__)

CATEGORY_BY_MODE = {"essay": "essays", "work": "works", "lab": "lab"}
_GERMAN_SECTION = {"works": "werke", "essays": "aufsaetze", "lab": "labor"}
_LANGS = ("en", "de")
_MAX_KEY_LENGTH = 80
_COMMAND_TIMEOUT_SECONDS = 900

# Two builds at once would overwrite each other's output folder.
_deploy_lock = asyncio.Lock()


def _posts_root() -> Path:
    return settings.site_repo_dir / "src" / "content" / "posts"


def missing_config() -> list[str]:
    """What is needed to write and deploy, and is not there."""
    missing: list[str] = []
    if not _posts_root().is_dir():
        missing.append(f"site repository at {settings.site_repo_dir}")
    for tool in ("npm", "npx"):
        if shutil.which(tool) is None:
            missing.append(tool)
    return missing


def public_url(category: str, lang: str, slug: str) -> str:
    base = settings.site_base_url.rstrip("/")
    if lang == "en":
        return f"{base}/{category}/{slug}/"
    return f"{base}/de/{_GERMAN_SECTION[category]}/{slug}/"


def _frontmatter_value(path: Path, field: str) -> str | None:
    text = path.read_text(encoding="utf-8")
    match = re.search(rf'^{field}:\s*"?([^"\r\n]*)"?\s*$', text, re.MULTILINE)
    return match.group(1) if match else None


def _existing_slugs() -> set[str]:
    slugs: set[str] = set()
    for path in _posts_root().glob("*/*/*.md"):
        slug = _frontmatter_value(path, "slug")
        if slug:
            slugs.add(slug)
    return slugs


def _with_counter(candidate: str, is_free) -> str:
    """The candidate, or the same with -2, -3, … when it is taken."""
    if is_free(candidate):
        return candidate
    counter = 2
    while not is_free(f"{candidate}-{counter}"):
        counter += 1
    return f"{candidate}-{counter}"


def _folder_key(title: str, lang: str, category: str) -> str:
    slug = _slugify(title, lang)
    base = slug.removesuffix(f"-{lang}") if slug else uuid.uuid4().hex[:12]
    base = base[:_MAX_KEY_LENGTH].rstrip("-")
    return _with_counter(base, lambda key: not (_posts_root() / category / key).exists())


def _copy_pictures(images: list[Image], target: Path, key: str) -> list[Picture]:
    target.mkdir(parents=True)
    pictures: list[Picture] = []
    for number, image in enumerate(images, 1):
        source = resolve_image_path(image)
        if not source.exists():
            raise FileNotFoundError(f"Source image missing on disk: {source}")
        name = f"{key}-{number:02d}{source.suffix.lower()}"
        shutil.copy2(source, target / name)
        pictures.append(Picture(filename=name, alt=image.wp_alt_text or ""))
    return pictures


def _render_body(
    mode: str,
    block: dict,
    lang: str,
    pictures: list[Picture],
    singulart_links: list[dict] | None,
    parent_series: dict[str, str] | None,
    videos: list[Video] | None,
) -> str:
    if mode == "essay":
        return render_essay(block, lang, pictures, videos)
    if mode == "work":
        return render_work(block, lang, pictures, singulart_links, parent_series, videos)
    return render_lab(block, lang, pictures, videos)


def write_post(
    *,
    mode: str,
    bodies: dict[str, dict],
    languages: tuple[str, ...],
    images: list[Image],
    group_id: uuid.UUID,
    series_name: str | None = None,
    parent_series: dict[str, str] | None = None,
    singulart_links: list[dict] | None = None,
    videos: list[Video] | None = None,
) -> dict[str, Any]:
    """Write a draft post (images, then one Markdown file per language).

    Returns {category, key, folder, files: {lang: path}, urls: {lang: url}}.
    Nothing is left behind if a step fails.
    """
    category = CATEGORY_BY_MODE[mode]
    first = languages[0]
    key = _folder_key(bodies[first]["title"], first, category)
    folder = _posts_root() / category / key
    taken = _existing_slugs()

    files: dict[str, str] = {}
    urls: dict[str, str] = {}
    try:
        pictures = _copy_pictures(images, folder / "images", key)
        for lang in languages:
            block = bodies[lang]
            slug = _with_counter(
                _slugify(block["title"], lang) or f"{key}-{lang}",
                lambda s: s not in taken,
            )
            taken.add(slug)
            head = frontmatter({
                "title":          block["title"],
                "slug":           slug,
                "lang":           lang,
                "category":       category,
                "date":           date.today().isoformat(),
                "excerpt":        block["excerpt"],
                "seoDescription": block.get("meta_description"),
                "focusKeyword":   block.get("focus_keyphrase"),
                "displayTitle":   series_name if mode == "work" else None,
                "cover":          f"./images/{pictures[0].filename}",
                "coverAlt":       pictures[0].alt,
                "tags":           block.get("tags") or [],
                "draft":          True,
                "edited":         True,
                "artRiumGroup":   str(group_id),
            })
            text = _render_body(mode, block, lang, pictures, singulart_links, parent_series, videos)
            path = folder / f"{lang}.md"
            path.write_text(head + text, encoding="utf-8", newline="\n")
            files[lang] = str(path)
            urls[lang] = public_url(category, lang, slug)
    except Exception:
        shutil.rmtree(folder, ignore_errors=True)
        raise

    return {"category": category, "key": key, "folder": str(folder), "files": files, "urls": urls}


async def ensure_image_metadata(image: Image, db: AsyncSession) -> None:
    """Give an image its alt text and SEO fields via the VLM, once."""
    if image.wp_alt_text:
        return
    source = resolve_image_path(image)
    if not source.exists():
        raise FileNotFoundError(f"Source image missing on disk: {source}")
    vlm_jpg, _ = await prepare_for_vlm(source)
    metadata = await analyze_image(
        vlm_jpg,
        title=image.title,
        notes=image.notes,
        language=settings.wp_default_language,
    )
    image.wp_seo_title = metadata["seo_title"]
    image.wp_alt_text = metadata["alt_text"]
    image.wp_seo_description = metadata["seo_description"]
    image.wp_caption = metadata["caption"]
    await db.commit()


async def generate_site_article(
    images: list[Image],
    db: AsyncSession,
    *,
    mode: str,
    series_name: str | None = None,
    parent_series: dict[str, str] | None = None,
    singulart_links: list[dict] | None = None,
    user_notes: str | None = None,
    artist_mode: str = "third_person",
    languages: list[str] | None = None,
    videos: list[Video] | None = None,
) -> dict:
    """Write an EN+DE article with the LLM and save it as a draft post."""
    if mode not in CATEGORY_BY_MODE:
        raise ValueError(f"mode must be one of {tuple(CATEGORY_BY_MODE)}, got {mode!r}")
    if not images:
        raise ValueError("generate_site_article requires at least one image")

    selected = tuple(lang for lang in _LANGS if not languages or lang in languages)
    if not selected:
        raise ValueError(f"No supported languages selected, got {languages!r}")

    jpgs = await _encode_for_vlm(images)
    title_hints, alt_texts, notes_list = _meta_hints_for(images)
    bodies = await write_modal_article(
        jpgs,
        mode=mode,
        series_name=series_name,
        parent_series=parent_series,
        has_singulart=bool(singulart_links),
        title_hints=title_hints,
        alt_texts=alt_texts,
        notes_list=notes_list,
        user_notes=user_notes,
        artist_mode=artist_mode,
        video_descriptions=_video_descriptions_for_prompt(videos),
        video_frame_jpgs=await _extract_video_frame_samples(videos),
    )

    group_id = uuid.uuid4()
    image_ids = [image.id for image in images]
    post = write_post(
        mode=mode,
        bodies=bodies,
        languages=selected,
        images=images,
        group_id=group_id,
        series_name=series_name,
        parent_series=parent_series,
        singulart_links=singulart_links,
        videos=videos,
    )

    articles: list[dict] = []
    for lang in selected:
        block = bodies[lang]
        db.add(Article(
            title=block["title"],
            body_md=_flatten_modal_body_for_search(block, mode),
            excerpt=block["excerpt"],
            tags=block.get("tags") or None,
            language=lang,
            translation_group_id=group_id,
            wp_link=post["urls"][lang],
            status="draft",
            image_ids=image_ids,
        ))
        articles.append({
            "language":         lang,
            "url":              post["urls"][lang],
            "file":             post["files"][lang],
            "category":         post["category"],
            "key":              post["key"],
            "status":           "draft",
            "title":            block["title"],
            "excerpt":          block["excerpt"],
            "tags":             block.get("tags") or [],
            "mode":             mode,
            "meta_description": block.get("meta_description") or "",
            "focus_keyphrase":  block.get("focus_keyphrase") or "",
            "og_image_idea":    block.get("og_image_idea") or "",
        })
    await db.commit()

    return {
        "translation_group_id": str(group_id),
        "image_ids":            [str(i) for i in image_ids],
        "mode":                 mode,
        "kind":                 "modal",
        "category":             post["category"],
        "key":                  post["key"],
        "articles":             articles,
    }


def _post_files(category: str, key: str) -> list[Path]:
    folder = _posts_root() / category / key
    return [folder / f"{lang}.md" for lang in _LANGS if (folder / f"{lang}.md").exists()]


def _set_draft(files: list[Path], draft: bool) -> None:
    value = "true" if draft else "false"
    for path in files:
        text = path.read_text(encoding="utf-8")
        new_text, count = re.subn(r"^draft: (true|false)$", f"draft: {value}", text, count=1, flags=re.MULTILINE)
        if count != 1:
            raise ValueError(f"No draft flag found in {path}")
        path.write_text(new_text, encoding="utf-8", newline="\n")


def list_drafts() -> list[dict]:
    """Drafts this tool wrote. Other drafts in the site (private posts) stay out of reach."""
    drafts: list[dict] = []
    for category in CATEGORY_BY_MODE.values():
        for folder in sorted((_posts_root() / category).glob("*")):
            files = _post_files(category, folder.name)
            if not files or not _frontmatter_value(files[0], "artRiumGroup"):
                continue
            if _frontmatter_value(files[0], "draft") != "true":
                continue
            drafts.append({
                "category":  category,
                "key":       folder.name,
                "title":     _frontmatter_value(files[0], "title") or folder.name,
                "languages": [path.stem for path in files],
                "folder":    str(folder),
            })
    return drafts


def _run_command(arguments: list[str]) -> None:
    done = subprocess.run(
        arguments,
        cwd=settings.site_repo_dir,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=_COMMAND_TIMEOUT_SECONDS,
    )
    if done.returncode != 0:
        tail = (done.stderr or done.stdout or "").strip()[-1500:]
        raise RuntimeError(f"{Path(arguments[0]).stem} {arguments[1]} failed: {tail}")


async def deploy_site() -> None:
    """Build the site and put it live on Cloudflare Pages."""
    npm = shutil.which("npm")
    npx = shutil.which("npx")
    if npm is None or npx is None:
        raise RuntimeError("npm and npx must be on PATH to deploy the site")
    async with _deploy_lock:
        await asyncio.to_thread(_run_command, [npm, "run", "build"])
        await asyncio.to_thread(_run_command, [
            npx, "wrangler@4", "pages", "deploy", "dist",
            "--project-name", settings.site_pages_project,
            "--branch", settings.site_production_branch,
            "--commit-dirty=true",
        ])


async def publish_post(db: AsyncSession, category: str, key: str) -> None:
    """Take a draft live. On any failure it goes back to being a draft."""
    files = _post_files(category, key)
    if not files:
        raise FileNotFoundError(f"No post at {category}/{key}")
    group = _frontmatter_value(files[0], "artRiumGroup")
    if not group:
        raise ValueError(f"{category}/{key} was not written by this tool")

    _set_draft(files, False)
    try:
        await deploy_site()
    except Exception:
        _set_draft(files, True)
        raise

    await db.execute(
        update(Article)
        .where(Article.translation_group_id == uuid.UUID(group))
        .values(status="published")
    )
    await db.commit()
    logger.info("Published %s/%s", category, key)
