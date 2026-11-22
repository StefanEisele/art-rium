"""
Instagram planning API — prepare, list, update and delete planned posts.

Feed posts (mixed image+video carousels), reels and stories are prepared as a
file package for the phone, which shares them into the Instagram app and
schedules them there (services/instagram/handover.py). art-rium stopped
publishing through the Graph API / Pi outpost on 2026-11-21; rows from those
routes stay listed, read-only.
"""
import uuid
import logging
from datetime import datetime, timezone
from typing import Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy import select, desc, asc
from sqlalchemy.ext.asyncio import AsyncSession

from core.auth import require_auth
from core.config import settings
from core.db import get_db
from core.models import InstagramPost, Image, Video
from core.tasks import safe_create_task
from services.image.rendition import delivered_size, primary_filename
from services.instagram.collaborators import (
    DEFAULT_COLLABORATORS,
    HANDOVER_MAX_COLLABORATORS,
    MAX_COLLABORATORS,
    PRESETS as COLLAB_PRESETS,
    limit_for as collaborator_limit,
)
from services.instagram.collaborators import normalize as normalize_collaborators
from services.instagram.companions import find_companion
from services.instagram.crops import ensure_post_crops
from services.instagram.framing import (
    FEED_MAX_RATIO,
    FEED_MIN_RATIO,
    FRAME_AUTO,
    FRAME_CHOICES,
    FRAME_RATIOS,
    frame_ratio as compute_frame_ratio,
)
from services.instagram.media import replace_media_items
from services.instagram import handover as handover_svc

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/instagram", dependencies=[Depends(require_auth)])


# ── Pydantic schemas ──────────────────────────────────────────────────────────


class MediaItem(BaseModel):
    """One ordered child of a feed-carousel: an image OR a video."""
    kind: Literal["image", "video"]
    id: uuid.UUID
    # How this child meets the post's frame. 'fit' hands Instagram the picture
    # as it is and lets it pad the sides; 'fill' pre-crops it to the frame.
    # `crop_offset` slides the crop window along the axis being cut: 0 keeps
    # the top/left, 1 the bottom/right. Videos are always published 'fit'.
    crop_mode: Literal["fit", "fill"] = "fit"
    crop_offset: float = Field(default=0.5, ge=0.0, le=1.0)


class PostCreate(BaseModel):
    kind: Optional[str] = "feed"                            # "feed" (mixed image+video carousel) | "reel" (standalone, 1–4 videos) | "story" (1–10 slides)
    # Preferred input for kind='feed': ordered media list (1–10), can mix images and videos.
    media: Optional[list[MediaItem]] = Field(default=None, max_length=10)
    # Legacy image-only inputs — accepted for back-compat. Ignored when `media` is set.
    image_id: Optional[uuid.UUID] = None                    # primary / first image
    carousel_image_ids: Optional[list[uuid.UUID]] = None    # additional images (2nd…10th)
    reel_video_ids: Optional[list[uuid.UUID]] = None        # 1–4 source videos to concat for kind='reel'
    caption: Optional[str] = None
    # IG usernames invited as co-authors. The count is enforced by
    # normalize_collaborators() *after* de-duplication, not by a max_length
    # here — otherwise "@alice, @Alice, @bob, @carol" would be rejected as 4.
    collaborators: Optional[list[str]] = None
    scheduled_at: datetime          # client computes this (incl. offset logic)
    story_delay_minutes: Optional[int] = None  # null = off; N = N min after feed/reel
    reel_delay_minutes:  Optional[int] = None  # null = off; N = N min after feed (kind='feed' only)
    companion_time: Optional[str] = "18:23"    # "HH:MM" — day+ delays snap to this time
    reel_video_id: Optional[uuid.UUID] = None  # use an existing generated video for the companion Reel (kind='feed' only)
    dispatch_target: Optional[str] = "handover"  # only "handover" (finished in the Instagram app) is accepted now
    music_note: Optional[str] = None           # handover only: what the app should add (library music)
    # Frame Instagram renders the post in: "auto" (the first child's ratio,
    # clamped into 4:5…1.91:1 — what Instagram does anyway) or a pinned choice.
    frame_ratio: Optional[str] = FRAME_AUTO
    # Meta's is_ai_generated self-disclosure. Omitted → the configured default.
    ai_label: Optional[bool] = None


class PostUpdate(BaseModel):
    caption: Optional[str] = None
    collaborators: Optional[list[str]] = None   # explicit null clears; count checked after de-dupe
    scheduled_at: Optional[datetime] = None
    status: Optional[str] = None    # scheduled | posted | cancelled
    media: Optional[list[MediaItem]] = Field(default=None, max_length=10)  # full ordered replacement; overrides carousel_image_ids
    carousel_image_ids: Optional[list[uuid.UUID]] = None
    story_delay_minutes: Optional[int] = None  # use model_fields_set to detect explicit null
    reel_delay_minutes:  Optional[int] = None
    companion_time: Optional[str] = None
    reel_video_id: Optional[uuid.UUID] = None
    frame_ratio: Optional[str] = None
    ai_label: Optional[bool] = None
    music_note: Optional[str] = None


# Companions are automation (story/reel published after the feed post), which
# the handover path does not do: the app posts there.
_COMPANION_FIELDS = ("story_delay_minutes", "reel_delay_minutes", "reel_video_id")

# feed = carousel post, reel = 1–4 videos stitched, story = 1–10 story slides.
# Feed and story both keep their pictures in instagram_post_media.
POST_KINDS = ("feed", "reel", "story")
MEDIA_KINDS = ("feed", "story")


def _reject_companions_on_handover(body: BaseModel) -> None:
    sent = [f for f in _COMPANION_FIELDS if getattr(body, f, None) is not None]
    if sent:
        raise HTTPException(
            status_code=400,
            detail=f"{', '.join(sent)}: companions are not available on the handover path "
                   "(story and reel are made in the Instagram app there)",
        )


def _clean_note(note: str | None) -> str | None:
    return (note or "").strip() or None


# ── Helpers ───────────────────────────────────────────────────────────────────

def _image_ids_in_order(post: InstagramPost) -> list[uuid.UUID]:
    """Image IDs in carousel position order (skips video children).
    Empty list for kind='reel' rows."""
    return [m.image_id for m in sorted(post.media, key=lambda m: m.position)
            if m.kind == "image" and m.image_id]


def _video_ids_in_carousel(post: InstagramPost) -> list[uuid.UUID]:
    """Video IDs that sit inside the feed-carousel (kind='video' media items).
    Distinct from `reel_video_ids` (kind='reel' source clips) and from
    `reel_video_id` (companion-reel pointer)."""
    return [m.video_id for m in sorted(post.media, key=lambda m: m.position)
            if m.kind == "video" and m.video_id]


def _media_tuples_from_post(post: InstagramPost) -> list[tuple[str, uuid.UUID]]:
    """Current ordered (kind, id) list for a post, used for diff comparisons."""
    return [
        (m.kind, m.image_id if m.kind == "image" else m.video_id)
        for m in sorted(post.media, key=lambda m: m.position)
    ]


def _crop_specs_from_post(post: InstagramPost) -> list[tuple[str, float]]:
    """Current per-child (crop_mode, crop_offset), in position order."""
    return [
        (m.crop_mode, round(m.crop_offset, 3))
        for m in sorted(post.media, key=lambda m: m.position)
    ]


def _crop_specs_for(kind: str, items: list[MediaItem]) -> list[tuple[str, float]]:
    """A story is shown full screen in 9:16, where the feed frame means
    nothing: its children go out uncropped, whatever the client sent."""
    if kind == "story":
        return [("fit", 0.5) for _ in items]
    return _crop_specs_from_items(items)


def _crop_specs_from_items(items: list[MediaItem]) -> list[tuple[str, float]]:
    # A video child can only be published as-is — cropping one would mean
    # re-encoding it — so 'fill' is not accepted there, it is normalised away.
    return [
        (("fit" if it.kind == "video" else it.crop_mode), round(it.crop_offset, 3))
        for it in items
    ]


def _apply_crop_specs(post: InstagramPost, specs: list[tuple[str, float]]) -> None:
    """Write per-child crop settings onto the post's media rows, by position."""
    children = sorted(post.media, key=lambda m: m.position)
    for child, (mode, offset) in zip(children, specs):
        child.crop_mode = mode
        child.crop_offset = offset


async def _bake_crops(post: InstagramPost, db: AsyncSession) -> None:
    """Render the crop renditions this post's settings ask for.

    A crop that cannot be rendered is a 400 rather than a silent fallback:
    publishing the uncropped picture would quietly undo the framing the user
    just chose, and they would only find out by looking at the live post.
    """
    try:
        await ensure_post_crops(post, db)
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _validated_frame(value: str | None) -> str:
    frame = (value or FRAME_AUTO).lower()
    if frame not in FRAME_CHOICES:
        raise HTTPException(
            status_code=400,
            detail=f"frame_ratio must be one of {', '.join(FRAME_CHOICES)}",
        )
    return frame


def _legacy_to_media(image_id: uuid.UUID | None, carousel_image_ids: list[uuid.UUID] | None) -> list[MediaItem]:
    """Convert the old image-only API shape into a unified MediaItem list."""
    out: list[MediaItem] = []
    if image_id:
        out.append(MediaItem(kind="image", id=image_id))
    for cid in (carousel_image_ids or []):
        out.append(MediaItem(kind="image", id=cid))
    return out


async def _resolve_media_items(
    items: list[MediaItem],
    db: AsyncSession,
) -> list[tuple[str, uuid.UUID]]:
    """Validate that each MediaItem references an existing, ready row.
    Raises HTTPException on missing/not-ready media. Returns (kind, id) tuples
    suitable for replace_media_items()."""
    if not items:
        raise HTTPException(status_code=400, detail="At least one media item required")
    if len(items) > 10:
        raise HTTPException(status_code=400, detail="At most 10 media items per post")

    out: list[tuple[str, uuid.UUID]] = []
    for idx, item in enumerate(items):
        if item.kind == "image":
            if not await db.get(Image, item.id):
                raise HTTPException(status_code=404, detail=f"media[{idx}]: image {item.id} not found")
        elif item.kind == "video":
            vid = await db.get(Video, item.id)
            if not vid:
                raise HTTPException(status_code=404, detail=f"media[{idx}]: video {item.id} not found")
            if vid.status != "done" or not vid.filepath:
                raise HTTPException(status_code=400, detail=f"media[{idx}]: video {item.id} is not ready (status={vid.status!r})")
        out.append((item.kind, item.id))
    return out


def _serialize(
    post: InstagramPost,
    images: dict[uuid.UUID, "Image"] | None = None,
    videos: dict[uuid.UUID, "Video"] | None = None,
) -> dict:
    image_ids = _image_ids_in_order(post)
    primary_id = image_ids[0] if image_ids else None
    primary = (images or {}).get(primary_id) if primary_id else None
    story = find_companion(post, "story")
    reel = find_companion(post, "reel")
    d = {
        "id": str(post.id),
        "kind": post.kind,
        "image_id": str(primary_id) if primary_id else None,
        "carousel_image_ids": [str(i) for i in image_ids[1:]] if len(image_ids) > 1 else None,
        "reel_video_ids": [str(i) for i in post.reel_video_ids] if post.reel_video_ids else None,
        "is_carousel": len(post.media) > 1,
        "caption": post.caption,
        "collaborators": post.collaborators or None,
        "scheduled_at": post.scheduled_at.isoformat(),
        "status": post.status,
        "instagram_media_id": post.instagram_media_id,
        "story_delay_minutes":  story.delay_minutes if story else None,
        "reel_delay_minutes":   reel.delay_minutes if reel else None,
        "companion_time":       post.companion_time,
        "story_scheduled_at":   story.scheduled_at.isoformat() if story and story.scheduled_at else None,
        "reel_scheduled_at":    reel.scheduled_at.isoformat() if reel and reel.scheduled_at else None,
        "story_status":    story.status if story else None,
        "story_media_ids": story.media_ids if story else None,
        "reel_status":     reel.status if reel else None,
        "reel_media_id":   reel.media_id if reel else None,
        "reel_video_id":   str(reel.video_id) if reel and reel.video_id else None,
        "feed_creation_id": post.feed_creation_id,
        "reel_creation_id": reel.creation_id if reel else None,
        "remote_scheduled": bool(post.feed_creation_id),
        "frame_ratio":           post.frame_ratio,
        "ai_label":              post.ai_label,
        "dispatch_target":       post.dispatch_target,
        "music_note":            post.music_note,
        "outpost_id":            post.outpost_id,
        "outpost_status":        post.outpost_status,
        "outpost_reel_status":   reel.outpost_status if reel else None,
        "outpost_dispatched_at": post.outpost_dispatched_at.isoformat() if post.outpost_dispatched_at else None,
        "error":           post.error,
        "created_at": post.created_at.isoformat(),
        "updated_at": post.updated_at.isoformat(),
    }
    # Unified ordered media list — primary input shape for the Stage 4 frontend.
    # Mirrors instagram_post_media in position order, with the picker-relevant
    # display fields inlined per item.
    if images is not None or videos is not None:
        d["media"] = []
        for m in sorted(post.media, key=lambda m: m.position):
            # `width`/`height` travel with every child so the preview can lay
            # the post out in Instagram's frame without waiting for each file
            # to load, and so the frame itself can be computed here.
            item: dict = {
                "kind": m.kind, "position": m.position,
                "crop_mode": m.crop_mode, "crop_offset": m.crop_offset,
            }
            if m.kind == "image" and (images or {}).get(m.image_id):
                img = images[m.image_id]
                # The shape that gets published: a gallery crop changes it.
                shown_w, shown_h = delivered_size(img)
                item.update({
                    "id": str(img.id),
                    "filename": img.filename,
                    "title": img.title,
                    "url": f"/api/image/{img.filename}",
                    # What actually gets published (enhanced/grained rendition),
                    # so the preview judges the framing on the real picture.
                    "primary_url": f"/api/image/{primary_filename(img)}",
                    "thumb_url": f"/api/image/{img.filename}/thumb",
                    "width": shown_w,
                    "height": shown_h,
                })
            elif m.kind == "video" and (videos or {}).get(m.video_id):
                vid = videos[m.video_id]
                item.update({
                    "id": str(vid.id),
                    "filename": vid.filename,
                    "title": vid.title,
                    "url": f"/api/video/file/{vid.filename}" if vid.filename else None,
                    "thumb_url": f"/api/video/thumb/{vid.id}" if vid.status == "done" else None,
                    "width": vid.width,
                    "height": vid.height,
                })
            d["media"].append(item)

        # The frame Instagram will actually render this post in — the number
        # the preview draws, and the one the crops were baked against.
        first = d["media"][0] if d["media"] else None
        first_ratio = (
            (first.get("width") / first["height"])
            if first and first.get("width") and first.get("height") else None
        )
        d["frame_ratio_value"] = compute_frame_ratio(post.frame_ratio, first_ratio)
        d["feed_ratio_range"] = [FEED_MIN_RATIO, FEED_MAX_RATIO]

    if images is not None:
        # Primary image info (for timeline preview)
        if primary:
            d["image"] = {
                "filename": primary.filename,
                "title": primary.title,
                "url": f"/api/image/{primary.filename}",
                "thumb_url": f"/api/image/{primary.filename}/thumb",
            }
        # All carousel images (in position order; skips video children)
        d["carousel_images"] = [
            {
                "filename": images[i].filename,
                "thumb_url": f"/api/image/{images[i].filename}/thumb",
                "url": f"/api/image/{images[i].filename}",
            }
            for i in image_ids if i in images
        ]
    if videos is not None:
        # Reel source clips (kind='reel'): first-frame thumbnails so the
        # timeline preview can show the actual video instead of a placeholder.
        reel_ids = post.reel_video_ids or []
        d["reel_videos"] = [
            {
                "id": str(videos[i].id),
                "filename": videos[i].filename,
                "thumb_url": f"/api/video/thumb/{videos[i].id}" if videos[i].status == "done" else None,
            }
            for i in reel_ids if i in videos and videos[i].status == "done"
        ]
        # Companion reel video (kind='feed' with reel_video_id) — separate
        # field so the frontend can decide whether to badge the feed post.
        reel_companion = find_companion(post, "reel")
        if reel_companion and reel_companion.video_id and reel_companion.video_id in videos:
            cv = videos[reel_companion.video_id]
            d["reel_video"] = {
                "id": str(cv.id),
                "filename": cv.filename,
                "thumb_url": f"/api/video/thumb/{cv.id}" if cv.status == "done" else None,
            }
    return d


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.get("/posts")
async def list_posts(
    status: Optional[str] = Query(None),
    db: AsyncSession = Depends(get_db),
):
    """Return all scheduled posts ordered by scheduled_at ASC, with image info."""
    stmt = select(InstagramPost).order_by(asc(InstagramPost.scheduled_at))
    if status:
        stmt = stmt.where(InstagramPost.status == status)
    result = await db.execute(stmt)
    posts = result.scalars().all()

    # Batch-load all referenced images/videos (kind='reel' rows have no media children)
    image_ids: set[uuid.UUID] = set()
    video_ids: set[uuid.UUID] = set()
    for p in posts:
        for m in p.media:
            if m.kind == "image" and m.image_id:
                image_ids.add(m.image_id)
            elif m.kind == "video" and m.video_id:
                video_ids.add(m.video_id)
        if p.reel_video_ids:
            video_ids.update(p.reel_video_ids)
        reel = find_companion(p, "reel")
        if reel and reel.video_id:
            video_ids.add(reel.video_id)

    images: dict[uuid.UUID, Image] = {}
    if image_ids:
        img_result = await db.execute(select(Image).where(Image.id.in_(image_ids)))
        for img in img_result.scalars().all():
            images[img.id] = img

    videos: dict[uuid.UUID, Video] = {}
    if video_ids:
        vid_result = await db.execute(select(Video).where(Video.id.in_(video_ids)))
        for vid in vid_result.scalars().all():
            videos[vid.id] = vid

    return [_serialize(p, images, videos) for p in posts]


@router.get("/last-post")
async def get_last_post(db: AsyncSession = Depends(get_db)):
    """Return the latest scheduled_at among non-cancelled posts, or null."""
    stmt = (
        select(InstagramPost)
        .where(InstagramPost.status != "cancelled")
        .order_by(desc(InstagramPost.scheduled_at))
        .limit(1)
    )
    result = await db.execute(stmt)
    post = result.scalar_one_or_none()
    return {"scheduled_at": post.scheduled_at.isoformat() if post else None}


@router.post("/posts", status_code=201)
async def create_post(body: PostCreate, db: AsyncSession = Depends(get_db)):
    kind = (body.kind or "feed").lower()
    if kind not in POST_KINDS:
        raise HTTPException(status_code=400, detail="kind must be 'feed', 'reel' or 'story'")

    # Normalise to UTC
    scheduled_at = body.scheduled_at
    if scheduled_at.tzinfo is None:
        scheduled_at = scheduled_at.replace(tzinfo=timezone.utc)

    # Since 2026-11-21 art-rium no longer publishes through the Graph API (nor
    # the Pi outpost): every post is prepared here and finished in the app.
    # The older routes stay readable for the posts that already went out.
    dispatch_target = (body.dispatch_target or "handover").lower()
    if dispatch_target != "handover":
        raise HTTPException(
            status_code=400,
            detail="Automatic publishing is switched off; dispatch_target must be 'handover'",
        )
    _reject_companions_on_handover(body)

    try:
        collaborators = normalize_collaborators(
            body.collaborators, limit=collaborator_limit(dispatch_target),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    media_tuples: list[tuple[str, uuid.UUID]] = []
    crop_specs: list[tuple[str, float]] = []
    frame = _validated_frame(body.frame_ratio)

    if kind == "reel":
        # Standalone reel: validate the source-video list.
        if not body.reel_video_ids:
            raise HTTPException(status_code=400, detail="kind='reel' requires reel_video_ids")
        if len(body.reel_video_ids) > 4:
            raise HTTPException(status_code=400, detail="At most 4 source videos per reel")
        for vid_id in body.reel_video_ids:
            vid = await db.get(Video, vid_id)
            if not vid or vid.status != "done" or not vid.filepath:
                raise HTTPException(status_code=404, detail=f"Video {vid_id} not found or not ready")
        if body.reel_delay_minutes is not None:
            raise HTTPException(
                status_code=400,
                detail="reel_delay_minutes is for feed-companion reels; on kind='reel' the post itself is the reel.",
            )
        if body.image_id or body.carousel_image_ids or body.media:
            raise HTTPException(
                status_code=400,
                detail="kind='reel' must not include image_id / carousel_image_ids / media.",
            )
    else:
        # Feed / story: prefer the new `media` field; fall back to legacy image_id+carousel_image_ids.
        if body.reel_video_ids:
            raise HTTPException(status_code=400, detail="reel_video_ids is only valid for kind='reel'")
        items = body.media or _legacy_to_media(body.image_id, body.carousel_image_ids)
        if not items:
            raise HTTPException(status_code=400, detail=f"kind='{kind}' requires media (or legacy image_id)")
        media_tuples = await _resolve_media_items(items, db)
        crop_specs = _crop_specs_for(kind, items)

    post = InstagramPost(
        kind=kind,
        reel_video_ids=(body.reel_video_ids or None) if kind == "reel" else None,
        caption=body.caption,
        collaborators=collaborators,
        scheduled_at=scheduled_at,
        status="scheduled",
        companion_time=body.companion_time,
        dispatch_target=dispatch_target,
        music_note=_clean_note(body.music_note),
        frame_ratio=frame,
        # Not sent → the configured default. Everything this tool publishes is
        # generated, so the default is on; the client can still say otherwise.
        ai_label=(settings.instagram_ai_label_default
                  if body.ai_label is None else body.ai_label),
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )
    if kind in MEDIA_KINDS:
        await replace_media_items(post, media_tuples, db)
        _apply_crop_specs(post, crop_specs)
    else:
        # A reel has no carousel children, but the collection still has to be
        # *loaded* rather than merely empty: everything below the flush reads
        # post.media (crop baking, serialization), and reading an untouched
        # relationship on a row that has just become persistent makes SQLAlchemy
        # emit a SELECT from inside async code, which raises MissingGreenlet.
        # Assigning it here settles the collection while the row is still
        # pending, the same way the feed branch does by filling it.
        post.media = []
    db.add(post)
    # The crop has to exist before the package is built on the next lines.
    await db.flush()
    await _bake_crops(post, db)
    await db.commit()
    await db.refresh(post)
    logger.info(
        "Scheduled Instagram %s post %s for %s (target=%s)",
        kind, post.id, post.scheduled_at, dispatch_target,
    )

    # Nothing is published: build the phone's package now so it is ready
    # when the handover list is opened.
    safe_create_task(handover_svc.prebuild(post.id), name=f"handover_prebuild:{post.id}")

    images, videos = await _load_media_for_post(post, db)
    return _serialize(post, images, videos)


async def _load_images_for_post(post: InstagramPost, db: AsyncSession) -> dict[uuid.UUID, Image]:
    """Batch-fetch all referenced images for serialization. Empty for reels."""
    if post.kind == "reel":
        return {}
    image_ids = _image_ids_in_order(post)
    if not image_ids:
        return {}
    img_result = await db.execute(select(Image).where(Image.id.in_(image_ids)))
    return {i.id: i for i in img_result.scalars().all()}


async def _load_media_for_post(
    post: InstagramPost, db: AsyncSession,
) -> tuple[dict[uuid.UUID, Image], dict[uuid.UUID, Video]]:
    """Batch-fetch every Image and Video referenced by this post (carousel
    children, reel source clips, and the companion-reel pointer)."""
    image_ids = _image_ids_in_order(post)
    video_ids: set[uuid.UUID] = set(_video_ids_in_carousel(post))
    if post.reel_video_ids:
        video_ids.update(post.reel_video_ids)
    reel = find_companion(post, "reel")
    if reel and reel.video_id:
        video_ids.add(reel.video_id)

    images: dict[uuid.UUID, Image] = {}
    if image_ids:
        rs = await db.execute(select(Image).where(Image.id.in_(image_ids)))
        images = {i.id: i for i in rs.scalars().all()}

    videos: dict[uuid.UUID, Video] = {}
    if video_ids:
        rs = await db.execute(select(Video).where(Video.id.in_(video_ids)))
        videos = {v.id: v for v in rs.scalars().all()}

    return images, videos


@router.patch("/posts/{post_id}")
async def update_post(
    post_id: uuid.UUID,
    body: PostUpdate,
    db: AsyncSession = Depends(get_db),
):
    post = await db.get(InstagramPost, post_id)
    if not post:
        raise HTTPException(status_code=404, detail="Post not found")

    # Posts from the automatic routes (Graph API, Pi outpost) are history now:
    # editing one would reach for a publisher that is switched off.
    if post.dispatch_target != "handover":
        raise HTTPException(
            status_code=400,
            detail="Automatically published posts are read-only; automatic publishing is switched off",
        )
    _reject_companions_on_handover(body)

    if body.caption is not None:
        post.caption = body.caption
    if "collaborators" in body.model_fields_set:
        try:
            post.collaborators = normalize_collaborators(
                body.collaborators, limit=collaborator_limit(post.dispatch_target),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    if body.scheduled_at is not None:
        scheduled_at = body.scheduled_at
        if scheduled_at.tzinfo is None:
            scheduled_at = scheduled_at.replace(tzinfo=timezone.utc)
        post.scheduled_at = scheduled_at
    if body.status is not None:
        # handed_over means "the app has it"; scheduled is its undo.
        allowed = {"scheduled", "handed_over", "cancelled"}
        if body.status not in allowed:
            raise HTTPException(status_code=400, detail=f"status must be one of {sorted(allowed)}")
        post.status = body.status
    if "music_note" in body.model_fields_set:
        post.music_note = _clean_note(body.music_note)
    if "frame_ratio" in body.model_fields_set:
        post.frame_ratio = _validated_frame(body.frame_ratio)
    if "ai_label" in body.model_fields_set and body.ai_label is not None:
        post.ai_label = body.ai_label
    if body.media is not None:
        # Full mixed-media replacement (preferred Stage-2+ input).
        if post.kind not in MEDIA_KINDS:
            raise HTTPException(status_code=400, detail="media can only be edited on kind='feed' or 'story'")
        new_tuples = await _resolve_media_items(body.media, db)
        if new_tuples != _media_tuples_from_post(post):
            await replace_media_items(post, new_tuples, db)
        # Applied whether or not the media list itself changed — editing only a
        # crop leaves the identities alone but still changes the package.
        _apply_crop_specs(post, _crop_specs_for(post.kind, body.media))
    elif body.carousel_image_ids is not None:
        # Legacy image-only replacement — kept for frontend back-compat.
        primary = _image_ids_in_order(post)[:1]
        items: list[tuple[str, uuid.UUID]] = [("image", i) for i in primary]
        items.extend(("image", cid) for cid in body.carousel_image_ids)
        if items != _media_tuples_from_post(post):
            await replace_media_items(post, items, db)

    post.updated_at = datetime.now(timezone.utc)
    if post.kind in MEDIA_KINDS:
        await db.flush()
        await _bake_crops(post, db)
    await db.commit()

    # Done → the package has served its purpose; anything else may have
    # changed what it holds, and build_package only rebuilds on a change.
    if post.status == "handed_over":
        handover_svc.drop_package(post.id)
    elif post.status == "scheduled":
        safe_create_task(handover_svc.prebuild(post.id), name=f"handover_prebuild:{post.id}")

    images, videos = await _load_media_for_post(post, db)
    return _serialize(post, images, videos)


@router.delete("/posts/{post_id}", status_code=204)
async def delete_post(post_id: uuid.UUID, db: AsyncSession = Depends(get_db)):
    post = await db.get(InstagramPost, post_id)
    if not post:
        raise HTTPException(status_code=404, detail="Post not found")
    reel = find_companion(post, "reel")
    reel_filename = reel.video_filename if reel else None
    await db.delete(post)
    await db.commit()
    logger.info(f"Deleted Instagram post {post_id}")
    handover_svc.drop_package(post_id)

    if reel_filename:
        try:
            (settings.reels_dir / reel_filename).unlink(missing_ok=True)
        except Exception as exc:
            logger.warning("Could not delete reel slideshow %s: %s", reel_filename, exc)


@router.get("/framing-defaults")
async def framing_defaults():
    """Frame rules + the AI-label default, so the client doesn't have to keep
    its own copy of Meta's numbers or guess what a new post will be created
    with. The preview still does the ratio math locally (it has to, live), but
    it takes the constants from here."""
    return {
        "ai_label_default": settings.instagram_ai_label_default,
        "frames": {"auto": None, **FRAME_RATIOS},
        "feed_min_ratio": FEED_MIN_RATIO,
        "feed_max_ratio": FEED_MAX_RATIO,
        # The partner handles travel with the constants for the same reason
        # Meta's numbers do: one of these was wrong in the client for months,
        # and a wrong handle fails silently — the post publishes without the
        # collaboration. services/instagram/collaborators.py is the only
        # place they are written.
        "collaborator_presets": COLLAB_PRESETS,
        "collaborator_defaults": DEFAULT_COLLABORATORS,
        "max_collaborators": MAX_COLLABORATORS,
        "handover_max_collaborators": HANDOVER_MAX_COLLABORATORS,
    }


# ── Handover package ──────────────────────────────────────────────────────────

async def _package_or_http(post_id: uuid.UUID) -> list[handover_svc.PackageFile]:
    try:
        return await handover_svc.build_package(post_id)
    except handover_svc.NotAHandoverPost:
        raise HTTPException(status_code=404, detail="Not a handover post")
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/posts/{post_id}/handover")
async def handover_package(post_id: uuid.UUID):
    """The files the phone hands to the Instagram app, in carousel order.
    Built on first use (a reel concat can take a moment), then reused."""
    files = await _package_or_http(post_id)
    return {
        "files": [
            {
                "index": f.index, "kind": f.kind, "mime": f.mime, "size": f.size,
                "url": f"/api/instagram/posts/{post_id}/handover/{f.index}",
            }
            for f in files
        ],
    }


@router.get("/posts/{post_id}/handover/{index}")
async def handover_file(post_id: uuid.UUID, index: int):
    files = await _package_or_http(post_id)
    if not 0 <= index < len(files):
        raise HTTPException(status_code=404, detail="No such file in the package")
    f = files[index]
    ext = "jpg" if f.kind == "image" else "mp4"
    return FileResponse(
        f.path, media_type=f.mime,
        filename=f"art-rium-{post_id.hex[:8]}-{index + 1:02d}.{ext}",
    )
