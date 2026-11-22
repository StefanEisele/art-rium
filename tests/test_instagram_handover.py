"""The handover path: prepared by art-rium, published only by the Instagram app.

What must hold: no automatic path ever publishes a handover post, the
collaborator cap is the app's rather than the Graph API's 3, and the package
holds the files the automatic paths would publish, rebuilt only on a change.
"""
from __future__ import annotations

import asyncio
import io
import json
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from PIL import Image as PILImage

from core.config import settings
from routers import instagram as router
from services.instagram import collaborators, handover, publisher


# ── Collaborators: the cap depends on the path ───────────────────────────────

def test_handover_takes_more_collaborators_than_the_graph_api():
    names = [f"user{i}" for i in range(5)]
    assert collaborators.limit_for("local") == collaborators.MAX_COLLABORATORS == 3
    assert collaborators.limit_for("outpost") == 3
    with pytest.raises(ValueError, match="At most 3"):
        collaborators.normalize(names)
    assert collaborators.normalize(names, limit=collaborators.limit_for("handover")) == names


# ── Nothing automatic publishes a handover post ──────────────────────────────

def _create_body(**kw) -> router.PostCreate:
    return router.PostCreate(
        scheduled_at=datetime.now(timezone.utc) + timedelta(days=1),
        dispatch_target="handover", **kw,
    )


@pytest.mark.parametrize("field,value", [
    ("story_delay_minutes", 0), ("reel_delay_minutes", 60), ("reel_video_id", uuid.uuid4()),
])
def test_companions_are_refused_on_handover(field, value):
    # Rejected before the database is touched, hence db=None.
    with pytest.raises(HTTPException) as exc:
        asyncio.run(router.create_post(_create_body(**{field: value}), db=None))
    assert exc.value.status_code == 400 and field in exc.value.detail


# ── Automatic publishing is switched off (2026-11-21) ────────────────────────

@pytest.mark.parametrize("target", ["local", "outpost"])
def test_new_posts_cannot_take_an_automatic_route(target):
    body = router.PostCreate(
        scheduled_at=datetime.now(timezone.utc) + timedelta(days=1), dispatch_target=target,
    )
    with pytest.raises(HTTPException) as exc:
        asyncio.run(router.create_post(body, db=None))
    assert exc.value.status_code == 400 and "handover" in exc.value.detail


def test_the_default_route_is_handover():
    assert router.PostCreate(scheduled_at=datetime.now(timezone.utc)).dispatch_target == "handover"


def test_no_endpoint_publishes_any_more():
    paths = {r.path for r in router.router.routes}
    assert not any(p.endswith("/post-now") or p.endswith("/outpost-status") for p in paths)


def test_an_automatically_published_post_is_read_only():
    post = SimpleNamespace(dispatch_target="outpost", status="posted")

    class FakeDb:
        async def get(self, model, pk):
            return post

    with pytest.raises(HTTPException) as exc:
        asyncio.run(router.update_post(uuid.uuid4(), router.PostUpdate(caption="x"), db=FakeDb()))
    assert exc.value.status_code == 400 and "read-only" in exc.value.detail


def test_a_story_goes_out_uncropped_whatever_the_client_sent():
    items = [router.MediaItem(kind="image", id=uuid.uuid4(), crop_mode="fill", crop_offset=0.2)]
    assert router._crop_specs_for("story", items) == [("fit", 0.5)]
    assert router._crop_specs_for("feed", items) == [("fill", 0.2)]


def test_the_graph_publisher_refuses_a_handover_post(monkeypatch):
    # The one gate schedule_feed and publish_feed both pass through.
    post = SimpleNamespace(dispatch_target="handover", status="scheduled")

    class FakeSession:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def get(self, model, pk):
            return post

    monkeypatch.setattr(publisher, "AsyncSessionLocal", FakeSession)
    assert asyncio.run(publisher._load_post_snapshot(uuid.uuid4())) is None


# ── The package ──────────────────────────────────────────────────────────────

def _png(path: Path, size=(3000, 2400), colour=(200, 90, 40)) -> Path:
    PILImage.new("RGB", size, colour).save(path)
    return path


@pytest.fixture
def storage(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "storage_dir", tmp_path)
    return tmp_path


def _sources_from(monkeypatch, items):
    async def fake(post_id):
        return "feed", items
    monkeypatch.setattr(handover, "_sources", fake)


def test_package_is_a_large_jpeg_in_carousel_order(storage, monkeypatch):
    a = _png(storage / "a.png")
    b = _png(storage / "b.png", size=(1200, 1500))
    _sources_from(monkeypatch, [("image", a), ("image", b)])
    post_id = uuid.uuid4()

    files = asyncio.run(handover.build_package(post_id))

    assert [f.index for f in files] == [0, 1]
    assert all(f.mime == "image/jpeg" for f in files)
    first = PILImage.open(io.BytesIO(Path(files[0].path).read_bytes()))
    assert first.format == "JPEG"
    # Longer edge capped at 2160, not the Graph upload's 1080.
    assert max(first.size) == handover.IMAGE_MAX_EDGE
    # A smaller source is not blown up.
    assert PILImage.open(files[1].path).size == (1200, 1500)
    manifest = json.loads((handover.package_dir(post_id) / "manifest.json").read_text())
    assert len(manifest["files"]) == 2


def test_package_is_reused_until_a_source_changes(storage, monkeypatch):
    a = _png(storage / "a.png")
    _sources_from(monkeypatch, [("image", a)])
    post_id = uuid.uuid4()

    first = asyncio.run(handover.build_package(post_id))
    stamp = Path(first[0].path).stat().st_mtime_ns
    again = asyncio.run(handover.build_package(post_id))
    assert Path(again[0].path).stat().st_mtime_ns == stamp      # not rebuilt

    _png(a, colour=(30, 60, 90))                                 # an enhance, say
    rebuilt = asyncio.run(handover.build_package(post_id))
    assert PILImage.open(rebuilt[0].path).getpixel((5, 5))[2] > 60


def test_drop_package_removes_it(storage, monkeypatch):
    _sources_from(monkeypatch, [("image", _png(storage / "a.png"))])
    post_id = uuid.uuid4()
    asyncio.run(handover.build_package(post_id))
    handover.drop_package(post_id)
    assert not handover.package_dir(post_id).exists()


def test_a_missing_source_is_an_error_not_an_empty_package(storage, monkeypatch):
    _sources_from(monkeypatch, [("image", storage / "gone.png")])
    with pytest.raises(ValueError, match="missing"):
        asyncio.run(handover.build_package(uuid.uuid4()))
