"""
Articles API: generates EN+DE posts in the art-rium voice (Essay / Work / Lab)
and publishes them to the static artist site (see services/site_publisher/).
"""
import logging
import uuid
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.ext.asyncio import AsyncSession

from core.auth import require_auth
from core.config import settings
from core.db import get_db
from core.models import Image, Video
from core.tasks import safe_create_task
from services.article_writer import facts as article_facts
from services.article_writer import pipeline as article_writer
from services.ollama import chat as ollama_client
from services.site_publisher import publisher
from services.site_publisher import preview as site_preview
from services.wordpress import article_jobs
from services.youtube import client as yt_client
from services.youtube.uploader import upload_video_to_youtube

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/articles", dependencies=[Depends(require_auth)])

_ALLOWED_LANGUAGES = ("en", "de")


def _require_site_configured() -> None:
    missing = publisher.missing_config()
    if missing:
        raise HTTPException(status_code=400, detail=f"Site publishing not configured: {missing}")


class ParentSeries(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    url:  str = Field(min_length=1, description="Full URL to the parent series page on the artist's site")


class SingulartLink(BaseModel):
    title:         str = Field(min_length=1, max_length=200)
    url:           str = Field(min_length=1, description="Singulart product page URL")
    thumbnail_url: str = Field(min_length=1, description="Kept for the form; the site shows a text link only")


class InterviewAnswer(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    answer:   str = Field(default="", max_length=2000)


class ArticleGenerateRequest(BaseModel):
    image_ids: list[uuid.UUID] = Field(min_length=1, max_length=6, description="First image = cover.")
    video_ids: list[uuid.UUID] = Field(default_factory=list, max_length=6)
    mode:            Literal["essay", "work", "lab"]
    series_name:     str | None = None
    parent_series:   ParentSeries | None = None
    singulart_links: list[SingulartLink] | None = Field(default=None, max_length=10)
    notes:           str | None = Field(default=None, max_length=2000)
    answers:         list[InterviewAnswer] | None = Field(default=None, max_length=5, description="Answers to POST /questions")
    # Accepted for older clients and ignored: the house style is always first person.
    artist_mode:     Literal["first_person", "third_person"] = "first_person"
    languages:       list[str] = Field(default=list(_ALLOWED_LANGUAGES))
    publish:         bool = Field(default=False, description="If true, build and deploy right away. Default: draft.")

    @field_validator("languages")
    @classmethod
    def _check_languages(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("languages must contain at least one of 'en','de'")
        bad = [lang for lang in v if lang not in _ALLOWED_LANGUAGES]
        if bad:
            raise ValueError(f"languages contains unsupported codes: {bad}. Allowed: {_ALLOWED_LANGUAGES}")
        return list(dict.fromkeys(v))


class PublishRequest(BaseModel):
    category: Literal["essays", "works", "lab"]
    key:      str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$", max_length=120)


@router.get("/status")
async def status():
    """Health + config check for the site repository, Ollama and YouTube."""
    site_missing = publisher.missing_config()
    yt_missing = yt_client.missing_config()
    return {
        "site": {
            "configured": not site_missing,
            "missing":    site_missing,
            "repo_dir":   str(settings.site_repo_dir),
            "base_url":   settings.site_base_url,
        },
        "ollama": {
            "host":      settings.ollama_host,
            "vlm_model": settings.ollama_vlm_model,
            "llm_model": settings.ollama_llm_model,
            "reachable": await ollama_client.reachable(),
        },
        "youtube": {
            "configured":      not yt_missing,
            "missing":         yt_missing,
            "privacy_default": settings.youtube_privacy_default,
            "reachable":       await yt_client.reachable() if not yt_missing else False,
        },
    }


@router.post("/generate", dependencies=[Depends(_require_site_configured)])
async def generate_article(body: ArticleGenerateRequest, db: AsyncSession = Depends(get_db)):
    """Start an article job and return its id. It can take several minutes,
    so the work runs in a background task and the frontend polls /jobs/{id}."""
    for image_id in body.image_ids:
        if not await db.get(Image, image_id):
            raise HTTPException(status_code=404, detail=f"Image {image_id} not found")

    for video_id in body.video_ids:
        video = await db.get(Video, video_id)
        if not video:
            raise HTTPException(status_code=404, detail=f"Video {video_id} not found")
        if video.status != "done" or not video.filepath:
            raise HTTPException(
                status_code=400,
                detail=f"Video {video_id} is not ready (status={video.status!r}).",
            )

    if body.video_ids and yt_client.missing_config():
        raise HTTPException(
            status_code=400,
            detail=f"Cannot embed videos, YouTube not configured. Missing: {yt_client.missing_config()}.",
        )

    is_work = body.mode == "work"
    params = {
        "image_ids":       [str(i) for i in body.image_ids],
        "video_ids":       [str(v) for v in body.video_ids],
        "mode":            body.mode,
        "series_name":     body.series_name,
        "parent_series":   body.parent_series.model_dump() if (body.parent_series and is_work) else None,
        "singulart_links": [link.model_dump() for link in body.singulart_links] if (body.singulart_links and is_work) else None,
        "notes":           article_writer.notes_with_answers(body.notes, [a.model_dump() for a in body.answers or []]) or None,
        "artist_mode":     body.artist_mode,
        "languages":       body.languages,
        "publish":         body.publish,
    }
    job_id = await article_jobs.create_job(params)
    safe_create_task(_run_article_job(job_id, params), name=f"article_job:{job_id}")
    return {"job_id": job_id, "status": "queued"}


class QuestionsRequest(BaseModel):
    image_ids:   list[uuid.UUID] = Field(min_length=1, max_length=6)
    mode:        Literal["essay", "work", "lab"]
    series_name: str | None = None
    notes:       str | None = Field(default=None, max_length=2000)


@router.post("/questions")
async def interview_questions(body: QuestionsRequest, db: AsyncSession = Depends(get_db)):
    """Two or three questions for Stefan before writing, from the database
    facts and his notes. His answers go along with POST /generate."""
    images: list[Image] = []
    for image_id in body.image_ids:
        image = await db.get(Image, image_id)
        if not image:
            raise HTTPException(status_code=404, detail=f"Image {image_id} not found")
        images.append(image)
    facts = article_facts.collect(
        images, mode=body.mode, series_name=body.series_name, notes=body.notes,
        siblings=await article_facts.prompt_siblings(db, images),
    )
    running = any(job.get("status") in ("queued", "uploading", "generating") for job in article_jobs.list_jobs(limit=20))
    try:
        questions = await article_writer.interview(facts, job_running=running)
    except Exception as exc:
        logger.error("Interview questions failed: %s", exc, exc_info=True)
        raise HTTPException(status_code=502, detail=f"The model could not ask: {exc}") from exc
    return {"questions": questions, "notable": article_facts.notable(facts)}


@router.get("/jobs/{job_id}")
async def get_article_job(job_id: str):
    job = article_jobs.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found (may have been evicted or server restarted)")
    return job


@router.get("/jobs")
async def list_article_jobs(limit: int = 20):
    return article_jobs.list_jobs(limit=limit)


@router.get("/drafts", dependencies=[Depends(_require_site_configured)])
async def list_drafts():
    return publisher.list_drafts()


@router.post("/preview", dependencies=[Depends(_require_site_configured)])
async def preview(body: PublishRequest):
    """Build the site with its drafts (about half a minute, nothing when
    unchanged) and return where this post is in it, per language."""
    urls = site_preview.preview_urls(body.category, body.key)
    if not urls:
        raise HTTPException(status_code=404, detail=f"No post at {body.category}/{body.key}")
    try:
        built = await site_preview.build_preview()
    except Exception as exc:
        logger.error("Preview build failed: %s", exc, exc_info=True)
        raise HTTPException(status_code=502, detail=f"Preview build failed: {exc}") from exc
    return {"urls": urls, "built": built}


class DraftLanguage(BaseModel):
    fields: dict[str, str] = Field(default_factory=dict, description=f"Any of {publisher.EDITABLE_FIELDS}")
    review: list[str] | None = Field(default=None, max_length=200, description="Open review notes; None keeps them")
    body:   str | None = Field(default=None, max_length=200_000, description="Markdown after the frontmatter; None keeps it")


class DraftSaveRequest(PublishRequest):
    version:   str = Field(min_length=1, max_length=64, description="From GET /draft; guards against overwriting other edits")
    languages: dict[Literal["en", "de"], DraftLanguage] = Field(min_length=1)


def _draft_errors(exc: Exception) -> HTTPException:
    if isinstance(exc, FileNotFoundError):
        return HTTPException(status_code=404, detail=str(exc))
    if isinstance(exc, publisher.DraftChanged):
        return HTTPException(status_code=409, detail=f"{exc}. Reload the editor to see the current text.")
    return HTTPException(status_code=400, detail=str(exc))


@router.get("/draft", dependencies=[Depends(_require_site_configured)])
async def read_draft(
    category: Literal["essays", "works", "lab"],
    key: str = Query(pattern=r"^[a-z0-9][a-z0-9-]*$", max_length=120),
):
    """A draft's editable parts (fields, review notes, body) per language."""
    try:
        return publisher.read_draft(category, key)
    except (FileNotFoundError, ValueError) as exc:
        raise _draft_errors(exc) from exc


@router.put("/draft", dependencies=[Depends(_require_site_configured)])
async def save_draft(body: DraftSaveRequest):
    """Write the editor's changes into the draft's Markdown files."""
    try:
        return await publisher.save_draft(
            body.category, body.key, body.version,
            {lang: part.model_dump() for lang, part in body.languages.items()},
        )
    except (FileNotFoundError, ValueError, publisher.DraftChanged) as exc:
        raise _draft_errors(exc) from exc


class WeaveRequest(BaseModel):
    category: Literal["essays", "works", "lab"]
    lang:     Literal["en", "de"]
    question: str = Field(min_length=1, max_length=1000)
    before:   str = Field(default="", max_length=6000, description="The paragraph up to the question, plain text")
    after:    str = Field(default="", max_length=6000, description="The paragraph after the question, plain text")
    notes:    str = Field(min_length=1, max_length=2000, description="Stefan's answer, keywords are fine")


_MODE_BY_CATEGORY = {category: mode for mode, category in publisher.CATEGORY_BY_MODE.items()}


@router.post("/draft/weave")
async def weave_answer(body: WeaveRequest):
    """A proposal for the spot of an open question, written from Stefan's notes
    by the article model. Nothing is saved; the editor shows it for review."""
    running = any(job.get("status") in ("queued", "uploading", "generating") for job in article_jobs.list_jobs(limit=20))
    try:
        return await article_writer.weave_answer(
            lang=body.lang, mode=_MODE_BY_CATEGORY[body.category], question=body.question,
            before=body.before, after=body.after, notes=body.notes, job_running=running,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.error("Weaving an answer failed: %s", exc, exc_info=True)
        raise HTTPException(status_code=502, detail=f"The model could not write a proposal: {exc}") from exc


@router.post("/delete-draft", dependencies=[Depends(_require_site_configured)])
async def delete_draft(body: PublishRequest, db: AsyncSession = Depends(get_db)):
    """Remove a draft from the site. The folder moves to storage/deleted_drafts/."""
    try:
        moved_to = await publisher.delete_draft(db, body.category, body.key)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"status": "deleted", "moved_to": str(moved_to)}


@router.post("/publish", dependencies=[Depends(_require_site_configured)])
async def publish(body: PublishRequest, db: AsyncSession = Depends(get_db)):
    """Build and deploy the site with this draft live. Takes a minute or two."""
    try:
        await publisher.publish_post(db, body.category, body.key)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.error("Publishing %s/%s failed: %s", body.category, body.key, exc, exc_info=True)
        raise HTTPException(status_code=502, detail=f"Publishing failed, the post is still a draft: {exc}") from exc
    return {"status": "published"}


async def _run_article_job(job_id: str, params: dict) -> None:
    """Background runner with its own DB session."""
    from core.db import AsyncSessionLocal

    async with AsyncSessionLocal() as db:
        try:
            await article_jobs.update_job(job_id, status="running", phase="loading", message="Loading images…")

            images: list[Image] = []
            for image_id in params["image_ids"]:
                image = await db.get(Image, uuid.UUID(image_id))
                if not image:
                    raise RuntimeError(f"Image {image_id} not found")
                images.append(image)

            videos: list[Video] = []
            for video_id in params.get("video_ids") or []:
                video = await db.get(Video, uuid.UUID(video_id))
                if not video:
                    raise RuntimeError(f"Video {video_id} not found")
                videos.append(video)

            pending_videos = [v for v in videos if not v.youtube_video_id or not v.youtube_url]
            if pending_videos:
                for index, video in enumerate(pending_videos, 1):
                    await article_jobs.update_job(
                        job_id,
                        status="uploading",
                        phase="youtube",
                        message=f"Uploading video {index}/{len(pending_videos)} to YouTube…",
                    )
                    await upload_video_to_youtube(video, db)
                await db.commit()
                for video in videos:
                    await db.refresh(video)

            async def progress(message: str) -> None:
                await article_jobs.update_job(job_id, status="generating", phase="llm", message=message)

            await progress(f"Writing the {params['mode']} article: look, write, check, repair. About 6–10 minutes.")
            result = await publisher.generate_site_article(
                images,
                db,
                mode=params["mode"],
                series_name=params["series_name"],
                parent_series=params["parent_series"],
                singulart_links=params["singulart_links"],
                user_notes=params["notes"],
                languages=params["languages"],
                videos=videos or None,
                progress=progress,
            )

            if params["publish"]:
                await article_jobs.update_job(
                    job_id,
                    status="generating",
                    phase="deploy",
                    message="Building and deploying the site…",
                )
                await publisher.publish_post(db, result["category"], result["key"])
                for article in result["articles"]:
                    article["status"] = "published"

            await article_jobs.mark_done(job_id, result)
        except Exception as exc:
            logger.error("Article job %s failed: %s", job_id, exc, exc_info=True)
            await article_jobs.mark_failed(job_id, f"{type(exc).__name__}: {exc}")
