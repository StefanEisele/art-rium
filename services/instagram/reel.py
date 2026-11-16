"""
Remote-scheduled reel publisher.

Generates the slideshow MP4 (or reuses an existing Video row) and creates a
Graph API REELS container with `scheduled_publish_time` set, so Instagram
publishes it autonomously at the configured companion time. Once the
container reaches FINISHED, the local server is no longer required for the
reel to go live.

Companion publish time = companion_at(post.scheduled_at, reel_delay_minutes,
companion_time). The same offset semantics are used by the immediate-publish
fallback in workers/instagram_companion.py::publish_reel.
"""
from __future__ import annotations

import logging
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import httpx

from core.config import settings
from core.db import AsyncSessionLocal
from core.models import InstagramPost, Video
from core.scheduling import companion_at
from services.instagram.collaborators import container_field as collaborators_field
from services.instagram.companions import find_companion, get_or_create_companion
from services.instagram.graph import (
    REEL_POLL_INTERVAL,
    REEL_POLL_TIMEOUT,
    ai_label_field,
    create_media_container,
    missing_config,
    share_url,
    wait_container_ready,
)
from services.instagram.ig_video import ensure_ig_compatible
from services.instagram.media import load_media_refs, resolve_video_path
from services.instagram.publisher import MIN_REMOTE_LEAD_SECONDS
from workers.video_generator import generate_slideshow

logger = logging.getLogger(__name__)

ScheduleStatus = Literal["remote_scheduled", "failed", "skipped"]


def reel_publish_time(post: InstagramPost) -> datetime | None:
    """When the reel companion should publish, based on the feed schedule + delay."""
    reel = find_companion(post, "reel")
    if not reel or reel.delay_minutes is None:
        return None
    return companion_at(post.scheduled_at, reel.delay_minutes, post.companion_time)


async def schedule_reel(post_id: uuid.UUID) -> tuple[ScheduleStatus, str | None]:
    """
    Generate the reel video (if needed) and create a REELS container with
    scheduled_publish_time. Returns (status, creation_id).
    """
    missing = missing_config()
    if missing:
        logger.warning("schedule_reel %s skipped — missing config: %s", post_id, ", ".join(missing))
        return "skipped", None

    async with AsyncSessionLocal() as db:
        post = await db.get(InstagramPost, post_id)
        if not post or post.status != "scheduled" or post.dispatch_target == "handover":
            return "skipped", None
        reel = find_companion(post, "reel")
        if not reel or reel.delay_minutes is None:
            return "skipped", None
        if reel.creation_id:
            return "skipped", reel.creation_id

        publish_at = reel_publish_time(post)
        lead = (publish_at - datetime.now(timezone.utc)).total_seconds()
        if lead < MIN_REMOTE_LEAD_SECONDS:
            logger.info("schedule_reel %s skipped — only %ds lead, need ≥%ds",
                        post_id, lead, MIN_REMOTE_LEAD_SECONDS)
            return "skipped", None

        media_refs = await load_media_refs(post, db)
        image_paths = [
            settings.storage_dir / ref.filepath
            for ref in media_refs if ref.kind == "image"
        ]
        caption = post.caption or ""
        collaborators = post.collaborators or None
        ai_label = post.ai_label
        reel_video_id = reel.video_id
        existing_filename = reel.video_filename

    video_path, video_filename, kind = await _resolve_video(
        post_id, image_paths, reel_video_id, existing_filename,
    )

    creation_id, api_error = None, None
    try:
        async with httpx.AsyncClient(timeout=60) as client:
            creation_id = await create_media_container(
                client,
                {
                    "media_type":             "REELS",
                    "video_url":              share_url(video_filename, kind=kind),
                    "caption":                caption,
                    "share_to_feed":          "true",
                    "scheduled_publish_time": str(int(publish_at.timestamp())),
                    **collaborators_field(collaborators),
                    **ai_label_field(ai_label),
                },
                "reel container",
            )
            logger.info("schedule_reel %s — container %s, polling for FINISHED…", post_id, creation_id)

            await wait_container_ready(
                client, creation_id,
                max_wait=REEL_POLL_TIMEOUT,
                poll_interval=REEL_POLL_INTERVAL,
            )
    except Exception as exc:
        api_error = f"{type(exc).__name__}: {exc}"
        logger.error("schedule_reel %s failed: %s\n%s", post_id, exc, traceback.format_exc())

    async with AsyncSessionLocal() as db:
        post = await db.get(InstagramPost, post_id)
        if not post:
            return "skipped", None
        now = datetime.now(timezone.utc)
        reel = get_or_create_companion(post, "reel")
        if creation_id and not api_error:
            reel.creation_id    = creation_id
            reel.status         = "remote_scheduled"
            reel.scheduled_at   = publish_at
            reel.video_filename = video_filename if kind == "reel" else None
            post.error          = None
            post.updated_at     = now
            await db.commit()
            logger.info("schedule_reel %s → remote_scheduled (creation_id=%s, publish_at=%s)",
                        post_id, creation_id, publish_at.isoformat())
            return "remote_scheduled", creation_id

        reel.status     = "failed"
        post.error      = api_error or "Unknown error"
        post.updated_at = now
        await db.commit()
        return "failed", None


async def _resolve_video(
    post_id: uuid.UUID,
    image_paths: list[Path],
    reel_video_id: uuid.UUID | None,
    existing_filename: str | None,
) -> tuple[Path, str, str]:
    """
    Return (path, filename, kind) where kind is "video" (curated Video row) or
    "reel" (temp slideshow). Reuses an existing slideshow if filename already
    set on the post.
    """
    if reel_video_id:
        async with AsyncSessionLocal() as db:
            vid = await db.get(Video, reel_video_id)
        if not vid or vid.status != "done" or not vid.filepath:
            raise ValueError(f"Referenced video {reel_video_id} is not ready")
        path = await ensure_ig_compatible(resolve_video_path(vid))
        return path, path.name, "video"

    if existing_filename:
        path = settings.reels_dir / existing_filename
        if path.exists():
            logger.info("schedule_reel %s — reusing existing slideshow %s", post_id, existing_filename)
            return path, existing_filename, "reel"

    if not image_paths:
        raise ValueError("Reel companion needs images on the feed post (or an explicit reel_video_id)")

    settings.reels_dir.mkdir(parents=True, exist_ok=True)
    path = await generate_slideshow(
        image_paths,
        settings.reels_dir,
        ffmpeg_path=settings.ffmpeg_path,
    )
    return path, path.name, "reel"
