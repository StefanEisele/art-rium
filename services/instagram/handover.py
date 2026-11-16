"""
The handover path: a post art-rium prepares but never publishes.

The Graph API cannot add Instagram's library music, caps collaborators at 3
and has no access to the app's editor. A post with dispatch_target='handover'
therefore ends as a file package on the phone: the share sheet hands the files
to the Instagram app, which adds music and collaborators and schedules the post
itself. art-rium's job is to make the package and to remember what is done.

The package holds exactly what the automatic paths would publish (baked crops,
the enhanced/grained rendition, the soundtracked video, the concatenated reel),
resolved through the same helpers, so a post looks the same whichever way it
leaves. Only the image encode differs: the app recompresses on its own, so it
gets a larger JPEG than the Graph upload (whose 1080-px longest edge leaves a
4:5 picture at 864×1080, under the feed's 1080×1350).

Packages live in storage/handover/<post-id-hex>/ with a manifest; a
fingerprint over the source files decides whether a stored one still holds.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import shutil
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

from sqlalchemy import select

from core.config import settings
from core.db import AsyncSessionLocal
from core.imaging import prepare_jpg_for_web
from core.models import InstagramPost, Video
from services.instagram.crops import ensure_post_crops
from services.instagram.ig_video import ensure_ig_compatible
from services.instagram.media import load_media_refs, resolve_video_path
from services.instagram.reel_concat import concat_reel_videos

logger = logging.getLogger(__name__)

HANDOVER = "handover"
# Twice the feed width: room for the app's own downscale, still a small file.
IMAGE_MAX_EDGE = 2160
IMAGE_QUALITY = 92

_locks: dict[uuid.UUID, asyncio.Lock] = {}


@dataclass(slots=True)
class PackageFile:
    index: int
    kind: str      # 'image' | 'video'
    mime: str      # 'image/jpeg' | 'video/mp4'
    path: str      # absolute path on disk
    size: int


class NotAHandoverPost(LookupError):
    """The post does not exist or is not on the handover path."""


def package_dir(post_id: uuid.UUID) -> Path:
    return settings.storage_dir / "handover" / post_id.hex


def _fingerprint(sources: list[tuple[str, Path]]) -> str:
    h = hashlib.sha1()
    for kind, path in sources:
        st = path.stat()
        h.update(f"{kind}|{path}|{st.st_size}|{st.st_mtime_ns}\n".encode())
    return h.hexdigest()


async def _sources(post_id: uuid.UUID) -> tuple[str, list[tuple[str, Path]]]:
    """(post kind, ordered (kind, source path)) — what the automatic paths would read."""
    async with AsyncSessionLocal() as db:
        post = await db.get(InstagramPost, post_id)
        if not post or post.dispatch_target != HANDOVER:
            raise NotAHandoverPost(str(post_id))
        if post.kind == "reel":
            ids = list(post.reel_video_ids or [])
            rows = await db.execute(select(Video).where(Video.id.in_(ids)))
            videos = {v.id: v for v in rows.scalars().all()}
            ordered = [videos.get(i) for i in ids]
            if not ordered or any(v is None or v.status != "done" or not v.filepath for v in ordered):
                raise ValueError("One or more reel source videos are not ready")
            return "reel", [("video", resolve_video_path(v)) for v in ordered]
        # Same as both automatic paths: an image enhanced after scheduling is
        # re-cropped from its current rendition before the list is read.
        await ensure_post_crops(post, db)
        await db.commit()
        refs = await load_media_refs(post, db)
        if not refs:
            raise ValueError("Post has no media items")
        return "feed", [(r.kind, settings.storage_dir / r.filepath) for r in refs]


def _read_manifest(folder: Path, fingerprint: str) -> list[PackageFile] | None:
    try:
        data = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if data.get("fingerprint") != fingerprint:
        return None
    files = [PackageFile(**f) for f in data.get("files", [])]
    if not files or not all(Path(f.path).exists() for f in files):
        return None
    return files


async def build_package(post_id: uuid.UUID) -> list[PackageFile]:
    """The post's files in carousel order, built on first use and reused while
    the sources are unchanged. Raises NotAHandoverPost / ValueError."""
    lock = _locks.setdefault(post_id, asyncio.Lock())
    async with lock:
        kind, sources = await _sources(post_id)
        missing = [str(p) for _, p in sources if not p.exists()]
        if missing:
            raise ValueError(f"Source file missing: {', '.join(missing)}")
        fingerprint = _fingerprint(sources)
        folder = package_dir(post_id)
        cached = _read_manifest(folder, fingerprint)
        if cached is not None:
            return cached

        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True, exist_ok=True)
        paths: list[tuple[str, Path]] = []
        if kind == "reel":
            out = folder / "01.mp4"
            await concat_reel_videos([p for _, p in sources], out, ffmpeg_path=settings.ffmpeg_path)
            paths.append(("video", out))
        else:
            for i, (child, src) in enumerate(sources, start=1):
                if child == "image":
                    body, _ = await prepare_jpg_for_web(src, max_edge=IMAGE_MAX_EDGE, quality=IMAGE_QUALITY)
                    out = folder / f"{i:02d}.jpg"
                    out.write_bytes(body)
                    paths.append(("image", out))
                else:
                    # H.264/yuv420p in the feed's ratio range; a cached sibling
                    # when a transcode was needed, otherwise the source itself.
                    paths.append(("video", await ensure_ig_compatible(src)))

        files = [
            PackageFile(
                index=i, kind=k, mime="image/jpeg" if k == "image" else "video/mp4",
                path=str(p), size=p.stat().st_size,
            )
            for i, (k, p) in enumerate(paths)
        ]
        (folder / "manifest.json").write_text(
            json.dumps({"fingerprint": fingerprint, "files": [asdict(f) for f in files]}, indent=1),
            encoding="utf-8",
        )
        logger.info("Handover package for %s: %d file(s)", post_id, len(files))
        return files


async def prebuild(post_id: uuid.UUID) -> None:
    """Build in the background after a save, so the phone finds it ready."""
    try:
        await build_package(post_id)
    except NotAHandoverPost:
        pass
    except Exception as exc:  # the card shows the error again on demand
        logger.warning("Handover package for %s not built: %s", post_id, exc)


def drop_package(post_id: uuid.UUID) -> None:
    """Remove the stored package (the transcoded video siblings stay: shared)."""
    shutil.rmtree(package_dir(post_id), ignore_errors=True)
    _locks.pop(post_id, None)
