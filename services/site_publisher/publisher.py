"""
Publishes generated articles to the static artist site.

A post is a folder in the site's repository:
  src/content/posts/<essays|works|lab>/<key>/{en,de}.md + images/

Every article is written as a draft first, which the site leaves out of its
build. Publishing flips the flag, builds and deploys. If that fails the flag
goes back, so a failed publish never leaves a post marked as live.
"""
import asyncio
import hashlib
import json
import logging
import re
import shutil
import subprocess
import unicodedata
import uuid
from datetime import date, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import delete, update
from sqlalchemy.ext.asyncio import AsyncSession

from core.config import settings
from core.models import Article, Image, Video
from services.article_writer import facts as article_facts
from services.article_writer import pipeline as article_writer
from services.image.rendition import resolve_image_path
from services.site_publisher.markdown import (
    Picture,
    frontmatter,
    render_essay,
    render_lab,
    render_work,
)
from services.wordpress.orchestrator import (
    _extract_video_frame_samples,
    _video_descriptions_for_prompt,
)
from services.wordpress.renderers import _flatten_modal_body_for_search

logger = logging.getLogger(__name__)

CATEGORY_BY_MODE = {"essay": "essays", "work": "works", "lab": "lab"}
_GERMAN_SECTION = {"works": "werke", "essays": "aufsaetze", "lab": "labor"}
_LANGS = ("en", "de")
_MAX_KEY_LENGTH = 80
_COMMAND_TIMEOUT_SECONDS = 900
_TODO = re.compile(r"\[TODO:")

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


def _existing_slugs(category: str, lang: str) -> set[str]:
    """Slugs already used in this section and language. EN and DE live under
    different paths (/works/… and /de/werke/…), so both may share a slug."""
    slugs: set[str] = set()
    for path in _posts_root().glob(f"{category}/*/{lang}.md"):
        slug = _frontmatter_value(path, "slug")
        if slug:
            slugs.add(slug)
    return slugs


def slug_of(text: str) -> str:
    """URL slug: German umlauts spelled out, the rest folded to ASCII, kebab-case."""
    text = (text or "").translate(str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue", "Ä": "Ae", "Ö": "Oe", "Ü": "Ue", "ß": "ss"}))
    folded = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-zA-Z0-9]+", "-", folded).strip("-").lower()[:_MAX_KEY_LENGTH].rstrip("-")


def _with_counter(candidate: str, is_free) -> str:
    """The candidate, or the same with -2, -3, … when it is taken."""
    if is_free(candidate):
        return candidate
    counter = 2
    while not is_free(f"{candidate}-{counter}"):
        counter += 1
    return f"{candidate}-{counter}"


def _folder_key(name: str, category: str) -> str:
    base = slug_of(name) or uuid.uuid4().hex[:12]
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
        pictures.append(Picture(filename=name, alt=getattr(image, "wp_alt_text", None) or ""))
    return pictures


def _pictures_for(pictures: list[Picture], alts: list[str] | None) -> list[Picture]:
    """The copied pictures with this language's alt texts, where there are any."""
    alts = alts or []
    return [Picture(p.filename, (alts[i] if i < len(alts) and alts[i] else p.alt)) for i, p in enumerate(pictures)]


def _name_of(mode: str, block: dict, series_name: str | None) -> str:
    """What the folder and URL are named after: the series for a work, the title otherwise."""
    if mode == "work":
        return block.get("display_title") or series_name or block["title"]
    return block["title"]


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
    key = _folder_key(_name_of(mode, bodies[first], series_name), category)
    folder = _posts_root() / category / key

    files: dict[str, str] = {}
    urls: dict[str, str] = {}
    try:
        copied = _copy_pictures(images, folder / "images", key)
        for lang in languages:
            block = bodies[lang]
            taken = _existing_slugs(category, lang)
            slug = _with_counter(slug_of(_name_of(mode, block, series_name)) or key, lambda s: s not in taken)
            pictures = _pictures_for(copied, block.get("alts"))
            head = frontmatter({
                "title":          block["title"],
                "slug":           slug,
                "lang":           lang,
                "category":       category,
                "date":           date.today().isoformat(),
                "excerpt":        block["excerpt"],
                "seoDescription": block.get("meta_description"),
                "focusKeyword":   block.get("focus_keyphrase"),
                "displayTitle":   (block.get("display_title") or series_name) if mode == "work" else None,
                "cover":          f"./images/{pictures[0].filename}",
                "coverAlt":       pictures[0].alt,
                "tags":           block.get("tags") or [],
                "draft":          True,
                "edited":         True,
                "artRiumGroup":   str(group_id),
                # Open findings of the house-style checks, for Stefan. The site ignores the key.
                "artRiumReview":  block.get("review") or [],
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


async def generate_site_article(
    images: list[Image],
    db: AsyncSession,
    *,
    mode: str,
    series_name: str | None = None,
    parent_series: dict[str, str] | None = None,
    singulart_links: list[dict] | None = None,
    user_notes: str | None = None,
    languages: list[str] | None = None,
    videos: list[Video] | None = None,
    progress: article_writer.Progress | None = None,
) -> dict:
    """Write an EN+DE article (services/article_writer) and save it as a draft post."""
    if mode not in CATEGORY_BY_MODE:
        raise ValueError(f"mode must be one of {tuple(CATEGORY_BY_MODE)}, got {mode!r}")
    if not images:
        raise ValueError("generate_site_article requires at least one image")

    selected = tuple(lang for lang in _LANGS if not languages or lang in languages)
    if not selected:
        raise ValueError(f"No supported languages selected, got {languages!r}")

    paths = [resolve_image_path(image) for image in images]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Source image missing on disk: {missing[0]}")
    bodies = await article_writer.write_article(
        paths,
        images,
        mode=mode,
        series_name=series_name,
        notes=user_notes,
        parent_series=parent_series,
        has_singulart=bool(singulart_links),
        video_descriptions=_video_descriptions_for_prompt(videos),
        video_frames=await _extract_video_frame_samples(videos),
        languages=selected,
        progress=progress,
        siblings=await article_facts.prompt_siblings(db, images),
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
            "review":           block.get("review") or [],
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
            texts = [path.read_text(encoding="utf-8") for path in files]
            drafts.append({
                "category":  category,
                "key":       folder.name,
                "title":     _frontmatter_value(files[0], "title") or folder.name,
                "languages": [path.stem for path in files],
                "folder":    str(folder),
                # Open questions block publishing; the editor answers them.
                "todos":     sum(len(_TODO.findall(text)) for text in texts),
                "review":    sum(len(_read_fields(_split_post(text)[0])[1]) for text in texts),
            })
    return drafts


# ── Editing a draft ─────────────────────────────────────────────────────────
# The editor in the articles tool reads and writes the Markdown files line by
# line: only the fields below, the review list and the body change. Everything
# else in the frontmatter (slug, cover, tags, flags, hand-added keys) stays as
# it is, byte for byte.

EDITABLE_FIELDS = ("title", "displayTitle", "excerpt", "seoDescription", "focusKeyword", "coverAlt")
_REVIEW = "artRiumReview"


class DraftChanged(Exception):
    """The files changed on disk since the editor loaded them."""


def _split_post(text: str) -> tuple[list[str], str]:
    """Frontmatter lines (without the --- fences) and the body."""
    text = text.replace("\r\n", "\n")
    match = re.match(r"---\n(.*?)\n---\n", text, re.DOTALL)
    if not match:
        raise ValueError("No frontmatter")
    return match.group(1).split("\n"), text[match.end():].lstrip("\n")


def _yaml_string(raw: str) -> str:
    raw = raw.strip()
    if raw.startswith('"'):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return raw.strip('"')
    return raw.strip("'")


def _read_fields(head: list[str]) -> tuple[dict[str, str], list[str]]:
    fields: dict[str, str] = {}
    review: list[str] = []
    in_review = False
    for line in head:
        if in_review and line.startswith("  - "):
            review.append(_yaml_string(line[4:]))
            continue
        in_review = False
        key, sep, value = line.partition(":")
        if not sep or line.startswith((" ", "\t")):
            continue
        if key == _REVIEW:
            in_review = True
        elif key in EDITABLE_FIELDS:
            fields[key] = _yaml_string(value)
    return fields, review


def _write_fields(head: list[str], fields: dict[str, str], review: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    skipping = False
    for line in head:
        if skipping and line.startswith("  - "):
            continue
        skipping = False
        key = line.partition(":")[0]
        if key == _REVIEW and not line.startswith(" "):
            skipping = True          # written again at the end
            continue
        if key in fields and not line.startswith(" "):
            seen.add(key)
            if fields[key]:
                out.append(f"{key}: {json.dumps(fields[key], ensure_ascii=False)}")
            continue                 # an emptied field is left out, like frontmatter() does
        out.append(line)
    for key in EDITABLE_FIELDS:      # fields the file did not have yet
        if key in fields and key not in seen and fields[key]:
            out.append(f"{key}: {json.dumps(fields[key], ensure_ascii=False)}")
    if review:
        out.append(f"{_REVIEW}:")
        out.extend(f"  - {json.dumps(item, ensure_ascii=False)}" for item in review)
    return out


def _draft_files(category: str, key: str) -> list[Path]:
    """The files of a draft this tool wrote, or an error saying why not."""
    files = _post_files(category, key)
    if not files:
        raise FileNotFoundError(f"No post at {category}/{key}")
    if not _frontmatter_value(files[0], "artRiumGroup"):
        raise ValueError(f"{category}/{key} was not written by this tool")
    live = [path.name for path in files if _frontmatter_value(path, "draft") != "true"]
    if live:
        raise ValueError(f"{category}/{key} is live ({', '.join(live)}), only drafts can be edited here")
    return files


def _version(files: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()[:16]


def read_draft(category: str, key: str) -> dict:
    """A draft for the editor: per language its fields, review notes and body."""
    files = _draft_files(category, key)
    languages: dict[str, dict] = {}
    for path in files:
        head, body = _split_post(path.read_text(encoding="utf-8"))
        fields, review = _read_fields(head)
        slug = _frontmatter_value(path, "slug") or key
        languages[path.stem] = {
            "fields": fields,
            "review": review,
            "body":   body,
            "url":    public_url(category, path.stem, slug),
        }
    return {"category": category, "key": key, "version": _version(files), "languages": languages}


def _clean_field(value: Any) -> str:
    return " ".join(str(value or "").split())


async def save_draft(category: str, key: str, version: str, languages: dict[str, dict]) -> dict:
    """Write the editor's changes back. Refuses when the files changed since
    `version` was read (edited elsewhere in the meantime)."""
    async with _deploy_lock:        # a publish or preview build must not read half-written files
        files = _draft_files(category, key)
        if _version(files) != version:
            raise DraftChanged(f"{category}/{key} changed on disk since the editor opened it")
        by_lang = {path.stem: path for path in files}
        unknown = [lang for lang in languages if lang not in by_lang]
        if unknown:
            raise ValueError(f"{category}/{key} has no {', '.join(unknown)} version")

        new_texts: dict[Path, str] = {}
        for lang, change in languages.items():
            path = by_lang[lang]
            head, body = _split_post(path.read_text(encoding="utf-8"))
            fields = {k: _clean_field(v) for k, v in (change.get("fields") or {}).items() if k in EDITABLE_FIELDS}
            if "title" in fields and not fields["title"]:
                raise ValueError(f"{lang}: the title must not be empty")
            review = change.get("review")
            review = _read_fields(head)[1] if review is None else [_clean_field(item) for item in review if _clean_field(item)]
            new_body = change.get("body")
            new_body = body if new_body is None else new_body.replace("\r\n", "\n").strip("\n")
            head = _write_fields(head, fields, review)
            new_texts[path] = "---\n" + "\n".join(head) + "\n---\n\n" + new_body.rstrip() + "\n"

        for path, text in new_texts.items():
            path.write_text(text, encoding="utf-8", newline="\n")
    logger.info("Saved draft %s/%s (%s)", category, key, ", ".join(languages))
    return read_draft(category, key)


def deleted_drafts_dir() -> Path:
    return settings.storage_dir / "deleted_drafts"


async def delete_draft(db: AsyncSession, category: str, key: str) -> Path:
    """Take a draft out of the site. The folder is moved, not erased, to
    storage/deleted_drafts/<time>-<category>-<key>/, so a wrong click can be
    undone by moving it back. Live posts and posts this tool did not write
    stay untouched."""
    def check() -> tuple[Path, str]:
        files = _post_files(category, key)
        if not files:
            raise FileNotFoundError(f"No post at {category}/{key}")
        group = _frontmatter_value(files[0], "artRiumGroup")
        if not group:
            raise ValueError(f"{category}/{key} was not written by this tool")
        live = [path.name for path in files if _frontmatter_value(path, "draft") != "true"]
        if live:
            raise ValueError(f"{category}/{key} is live ({', '.join(live)}), only drafts can be deleted here")
        return files[0].parent, group

    # Under the deploy lock: a publish or preview build must not see the
    # folder half moved, and a publish that ran first has made it live.
    async with _deploy_lock:
        folder, group = check()
        target = deleted_drafts_dir() / f"{datetime.now():%Y%m%d-%H%M%S}-{category}-{key}"
        target.parent.mkdir(parents=True, exist_ok=True)
        await asyncio.to_thread(shutil.move, str(folder), str(target))

    await db.execute(
        delete(Article)
        .where(Article.translation_group_id == uuid.UUID(group))
        .where(Article.status == "draft")
    )
    await db.commit()
    logger.info("Deleted draft %s/%s (moved to %s)", category, key, target)
    return target


def _run_command(arguments: list[str], env: dict[str, str] | None = None) -> None:
    done = subprocess.run(
        arguments,
        cwd=settings.site_repo_dir,
        env=env,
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
    open_questions = [path.name for path in files if _TODO.search(path.read_text(encoding="utf-8"))]
    if open_questions:
        raise ValueError(f"{category}/{key} still has open [TODO: …] questions in {', '.join(open_questions)}. Answer them in the text first.")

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
