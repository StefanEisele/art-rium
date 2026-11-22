"""art-rium's tile for the Leitstand (D:/01_projects/28_dashboard).

Contract (27_grocery_cooking/docs/leitstand.md): werkzeug, titel, stand, ton
(ok | warn), at most four short text rows, hinweise = what someone should do.

What is worth a glance from elsewhere: is something rendering, what waits to
be handed to Instagram, and is a post overdue (its planned time has passed
and it was never ticked off as planned in the app).
"""
from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends
from sqlalchemy import asc, select
from sqlalchemy.ext.asyncio import AsyncSession

from core.auth import require_auth
from core.db import get_db
from core.models import InstagramPost
from core.tasks import job_tasks
from services.comfy import control as comfy_control

router = APIRouter(prefix="/api", dependencies=[Depends(require_auth)])

KIND_LABEL = {"feed": "Beitrag", "reel": "Reel", "story": "Story"}
WEEKDAY = ("Mo", "Di", "Mi", "Do", "Fr", "Sa", "So")
CHART_DAYS = 7


def _when(dt: datetime) -> str:
    # The desktop's own zone: Windows ships no tz database for zoneinfo.
    return dt.astimezone().strftime("%d.%m. %H:%M")


def week_chart(upcoming: list[InstagramPost], now: datetime) -> dict:
    """Posts waiting for the phone per day, today and the six days after (desktop's zone)."""
    today = now.astimezone().date()
    counts = [0] * CHART_DAYS
    for p in upcoming:
        day = (p.scheduled_at.astimezone().date() - today).days
        if 0 <= day < CHART_DAYS:
            counts[day] += 1
    bars = [{"label": "heute" if i == 0 else WEEKDAY[(today.weekday() + i) % 7], "wert": n}
            for i, n in enumerate(counts)]
    return {"art": "balken", "titel": "Posts, nächste 7 Tage", "text": f"{sum(counts)} geplant",
            "balken": bars}


def build_kachel(posts: list[InstagramPost], jobs: int, comfy: dict, now: datetime) -> dict:
    waiting = [p for p in posts if p.status == "scheduled" and p.dispatch_target == "handover"]
    overdue = [p for p in waiting if p.scheduled_at <= now]
    upcoming = [p for p in waiting if p.scheduled_at > now]

    if not comfy.get("reachable"):
        render = f"{jobs} Jobs · ComfyUI aus" if jobs else "ComfyUI aus"
    else:
        busy = comfy.get("running", 0) + comfy.get("pending", 0)
        render = f"{jobs} Jobs · {busy} in ComfyUI" if (jobs or busy) else "frei"

    rows = [
        {"label": "Render", "wert": render},
        {"label": "Zur Übergabe", "wert": str(len(waiting))},
    ]
    if upcoming:
        nxt = upcoming[0]
        rows.append({"label": "Nächster Post",
                     "wert": f"{_when(nxt.scheduled_at)} · {KIND_LABEL.get(nxt.kind, nxt.kind)}"})
    hints = []
    if overdue:
        n = len(overdue)
        hints.append(f"{n} Post{'s' if n > 1 else ''} überfällig: am iPhone an Instagram übergeben")
    return {
        "werkzeug": "art-rium",
        "titel": "art-rium",
        "grafik": week_chart(upcoming, now),
        "stand": now.isoformat(timespec="seconds"),
        "ton": "warn" if hints else "ok",
        "zeilen": rows,
        "hinweise": hints,
        "link": "/tools/instagram/",
    }


@router.get("/kachel")
async def kachel(db: AsyncSession = Depends(get_db)):
    rows = await db.execute(
        select(InstagramPost)
        .where(InstagramPost.status == "scheduled")
        .order_by(asc(InstagramPost.scheduled_at))
    )
    comfy = await comfy_control.queue_state()
    queue = {"reachable": comfy["reachable"], "running": len(comfy["running"]),
             "pending": len(comfy["pending"])}
    return build_kachel(list(rows.scalars().all()), len(job_tasks()), queue,
                        datetime.now(timezone.utc))
