"""
Instagram feed publisher — Single Source of Truth for putting a feed post on
Instagram via the Graph API.

Two paths:

  schedule_feed(post_id) -> (status, creation_id)
      Creates a container with `scheduled_publish_time` set; Instagram queues
      the publish itself, so the local server may be offline at the actual
      publish moment. Requires scheduled_at to be at least
      MIN_REMOTE_LEAD_SECONDS in the future.

  publish_feed(post_id) -> (status, media_id)
      Synchronously creates a container, polls until ready, then calls
      media_publish — used for /post-now and as a fallback when scheduled_at
      is too close to now to use remote scheduling.

The scheduling-vs-publishing flow is dictated by the Graph API: setting
`scheduled_publish_time` on container creation is mutually exclusive with
calling /media_publish — Instagram does the publish itself at the scheduled
moment. See https://developers.facebook.com/docs/instagram-api/guides/content-publishing
"""
from __future__ import annotations

import logging
import traceback
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Literal

import httpx

from core.config import settings
from core.db import AsyncSessionLocal
from core.models import InstagramPost
from core.scheduling import companion_at
from services.instagram.collaborators import container_field as collaborators_field
from services.instagram.companions import find_companion, get_or_create_companion
from services.instagram.crops import ensure_post_crops
from services.instagram.graph import (
    REEL_POLL_INTERVAL,
    REEL_POLL_TIMEOUT,
    ai_label_field,
    create_media_container,
    missing_config,
    publish_container,
    share_url,
    wait_container_ready,
)
from services.instagram.ig_video import ensure_ig_compatible
from services.instagram.media import MediaRef, load_media_refs

logger = logging.getLogger(__name__)

PublishStatus = Literal["posted", "failed", "skipped"]
ScheduleStatus = Literal["remote_scheduled", "failed", "skipped"]

# Instagram requires scheduled_publish_time to be ≥10 minutes in the future.
# We add a small buffer so the request itself doesn't slip past the boundary.
MIN_REMOTE_LEAD_SECONDS = 11 * 60


# ── Remote scheduling (server-independent) ───────────────────────────────────


async def schedule_feed(post_id: uuid.UUID) -> tuple[ScheduleStatus, str | None]:
    """
    Create the feed container with scheduled_publish_time set so Instagram
    publishes it autonomously. Returns (status, creation_id).

      remote_scheduled — container created, Instagram will publish at scheduled_at
      failed           — Graph API rejected (post.error populated)
      skipped          — config missing, lead time too short, or already scheduled
    """
    missing = missing_config()
    if missing:
        logger.warning("schedule_feed %s skipped — missing config: %s", post_id, ", ".join(missing))
        return "skipped", None

    snapshot = await _load_post_snapshot(post_id)
    if snapshot is None:
        return "skipped", None
    if snapshot.feed_creation_id:
        return "skipped", snapshot.feed_creation_id  # already scheduled remotely

    lead = (snapshot.scheduled_at - datetime.now(timezone.utc)).total_seconds()
    if lead < MIN_REMOTE_LEAD_SECONDS:
        logger.info("schedule_feed %s skipped — only %ds lead, need ≥%ds", post_id, lead, MIN_REMOTE_LEAD_SECONDS)
        return "skipped", None

    creation_id, api_error = await _call_graph_api(
        post_id, snapshot,
        scheduled_publish_time=int(snapshot.scheduled_at.timestamp()),
    )

    async with AsyncSessionLocal() as db:
        post = await db.get(InstagramPost, post_id)
        if not post:
            return "skipped", None
        if creation_id:
            post.feed_creation_id = creation_id
            post.error = None
            post.updated_at = datetime.now(timezone.utc)
            await db.commit()
            logger.info("schedule_feed %s → remote_scheduled (creation_id=%s)", post_id, creation_id)
            return "remote_scheduled", creation_id
        post.error = api_error or "Unknown error"
        post.updated_at = datetime.now(timezone.utc)
        await db.commit()
        return "failed", None


# ── Synchronous publish (post-now / short-lead fallback) ─────────────────────


async def publish_feed(post_id: uuid.UUID) -> tuple[PublishStatus, str | None]:
    """Publish a scheduled feed post immediately and return (status, media_id)."""
    missing = missing_config()
    if missing:
        logger.warning("publish_feed %s skipped — missing config: %s", post_id, ", ".join(missing))
        return "skipped", None

    snapshot = await _load_post_snapshot(post_id)
    if snapshot is None:
        return "skipped", None

    creation_id, api_error = await _call_graph_api(post_id, snapshot)

    media_id: str | None = None
    if creation_id:
        try:
            async with httpx.AsyncClient(timeout=30) as client:
                logger.info("publish_feed %s — waiting for container %s…", post_id, creation_id)
                await wait_container_ready(client, creation_id)
                media_id = await publish_container(client, creation_id, "publish container")
        except Exception as exc:
            api_error = f"{type(exc).__name__}: {exc}"
            logger.error("publish_feed %s publish step failed: %s\n%s", post_id, exc, traceback.format_exc())
            media_id = None

    return await _finalize_post(post_id, snapshot, media_id, api_error)


# ── Internal ─────────────────────────────────────────────────────────────────


@dataclass(slots=True)
class _Snapshot:
    """Plain-Python snapshot of post + ordered media children, decoupled from any DB session."""
    media:            list[MediaRef]
    caption:          str
    collaborators:    list[str] | None
    ai_label:         bool
    story_delay:      int | None
    reel_delay:       int | None
    companion_time:   str | None
    scheduled_at:     datetime
    feed_creation_id: str | None

    @property
    def is_carousel(self) -> bool:
        return len(self.media) > 1


async def _load_post_snapshot(post_id: uuid.UUID) -> _Snapshot | None:
    async with AsyncSessionLocal() as db:
        post = await db.get(InstagramPost, post_id)
        if not post or post.status != "scheduled":
            return None
        # A handover post is finished in the Instagram app, never through the
        # Graph API — the one gate both schedule_feed and publish_feed pass.
        if post.dispatch_target == "handover":
            logger.warning("Graph publish refused for handover post %s", post_id)
            return None
        # Refresh the crops before reading the media list: an image enhanced
        # after this post was scheduled has a newer source than its baked crop,
        # and load_media_refs would otherwise hand out the stale one.
        await ensure_post_crops(post, db)
        await db.commit()
        media = await load_media_refs(post, db)
        if not media:
            logger.warning("publish_feed %s has no media items", post_id)
            return None
        story = find_companion(post, "story")
        reel = find_companion(post, "reel")
        return _Snapshot(
            media=media,
            caption=post.caption or "",
            collaborators=post.collaborators or None,
            ai_label=post.ai_label,
            story_delay=story.delay_minutes if story else None,
            reel_delay=reel.delay_minutes if reel else None,
            companion_time=post.companion_time,
            scheduled_at=post.scheduled_at,
            feed_creation_id=post.feed_creation_id,
        )


async def _call_graph_api(
    post_id: uuid.UUID,
    snap: _Snapshot,
    *,
    scheduled_publish_time: int | None = None,
) -> tuple[str | None, str | None]:
    """
    Create a media container and return (creation_id, api_error).

    When `scheduled_publish_time` is provided, the container is created with
    that field set and the caller MUST NOT call /media_publish — Instagram
    schedules the publish itself.
    """
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            builder = _create_carousel_container if snap.is_carousel else _create_single_container
            container_id = await builder(
                client, post_id, snap,
                scheduled_publish_time=scheduled_publish_time,
            )
            return container_id, None
    except Exception as exc:
        api_error = f"{type(exc).__name__}: {exc}"
        logger.error("Graph API container creation %s failed: %s\n%s", post_id, exc, traceback.format_exc())
        return None, api_error


async def _child_payload(ref: MediaRef, *, is_carousel_item: bool) -> dict[str, str]:
    """Build the per-child media-container payload for Graph API.

    For carousel children, `is_carousel_item=true` is required and neither
    `caption` nor `collaborators` may be set — both belong on the parent
    container, and a child carrying them fails the whole call.

    Video children are routed through ensure_ig_compatible so any
    HEVC/10-bit master is transcoded to H.264/yuv420p before the share
    URL is built — Meta rejects everything else with error 2207082.
    """
    if ref.kind == "video":
        src = settings.storage_dir / ref.filepath
        ig_path = await ensure_ig_compatible(src)
        url = share_url(ig_path.name, kind="video")
        payload: dict[str, str] = {"video_url": url, "media_type": "VIDEO"}
    else:
        payload = {"image_url": share_url(ref.filename, kind=ref.share_kind)}
    if is_carousel_item:
        payload["is_carousel_item"] = "true"
    return payload


async def _create_single_container(
    client: httpx.AsyncClient, post_id: uuid.UUID, snap: _Snapshot,
    *, scheduled_publish_time: int | None = None,
) -> str:
    ref = snap.media[0]
    data = await _child_payload(ref, is_carousel_item=False)
    data["caption"] = snap.caption
    data.update(collaborators_field(snap.collaborators))
    data.update(ai_label_field(snap.ai_label))
    if scheduled_publish_time is not None:
        data["scheduled_publish_time"] = str(scheduled_publish_time)
    container_id = await create_media_container(client, data, f"create single {ref.kind} container")
    # Videos need transcode time before /media_publish; images are ready instantly.
    if ref.kind == "video":
        logger.info("publish_feed %s — waiting for single video container %s…", post_id, container_id)
        await wait_container_ready(
            client, container_id,
            max_wait=REEL_POLL_TIMEOUT, poll_interval=REEL_POLL_INTERVAL,
        )
    return container_id


async def _create_carousel_container(
    client: httpx.AsyncClient, post_id: uuid.UUID, snap: _Snapshot,
    *, scheduled_publish_time: int | None = None,
) -> str:
    child_ids: list[str] = []
    for ref in snap.media:
        item_id = await create_media_container(
            client,
            await _child_payload(ref, is_carousel_item=True),
            f"create carousel item {ref.filename}",
        )
        child_ids.append(item_id)
        logger.info("publish_feed %s — waiting for %s item %s (%s)…",
                    post_id, ref.kind, item_id, ref.filename)
        # Video carousel children take longer to transcode than image children.
        if ref.kind == "video":
            await wait_container_ready(
                client, item_id,
                max_wait=REEL_POLL_TIMEOUT, poll_interval=REEL_POLL_INTERVAL,
            )
        else:
            await wait_container_ready(client, item_id)

    # `collaborators` goes on the parent only — Meta rejects the call with
    # "param collaborators is not allowed" if a child container carries it.
    # `is_ai_generated` is documented the same way ("not available for carousel
    # children"), so it rides on the parent too.
    data: dict[str, str] = {
        "media_type": "CAROUSEL",
        "children":   ",".join(child_ids),
        "caption":    snap.caption,
        **collaborators_field(snap.collaborators),
        **ai_label_field(snap.ai_label),
    }
    if scheduled_publish_time is not None:
        data["scheduled_publish_time"] = str(scheduled_publish_time)
    return await create_media_container(client, data, "create carousel container")


async def _finalize_post(
    post_id: uuid.UUID, snap: _Snapshot,
    media_id: str | None, api_error: str | None,
) -> tuple[PublishStatus, str | None]:
    async with AsyncSessionLocal() as db:
        post = await db.get(InstagramPost, post_id)
        if not post:
            return "skipped", None

        now = datetime.now(timezone.utc)
        if media_id:
            post.status             = "posted"
            post.instagram_media_id = media_id
            post.error              = None
            post.updated_at         = now

            if snap.reel_delay is not None:
                reel = get_or_create_companion(post, "reel")
                reel.status = "pending"
                reel.scheduled_at = companion_at(now, snap.reel_delay, snap.companion_time)

            await db.commit()
            logger.info("publish_feed %s → posted (media_id=%s)", post_id, media_id)
            return "posted", media_id

        post.status     = "failed"
        post.error      = api_error or "Unknown error"
        post.updated_at = now
        await db.commit()
        return "failed", None
