"""Put the assembled Existential Echoes film into art-rium's videos table as a finished merge.

Mirrors routers/video.py's merge path: file at videos_dir/{id}_artrium.mp4, thumbnail
{id}_thumb.jpg, workflow='merge', n_images = number of sources. The delivery copy stays put.
Run from the project root (settings read .env from the working directory).
"""
import asyncio
import shutil
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sqlalchemy import select  # noqa: E402

from core.config import settings  # noqa: E402
from core.db import AsyncSessionLocal  # noqa: E402
from core.models import Video  # noqa: E402
from core.video_thumb import make_video_thumbnail, probe_video_dimensions, probe_video_duration  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from video_plan import SERIES_IDS, chain  # noqa: E402

SRC = settings.storage_dir / "deliveries/Existential_Echoes_creAtIva_video/Existential_Echoes_creAtIva_AR_2K.mp4"
TITLE = "Existential Echoes — creAtIva AR film (2K)"


async def main():
    async with AsyncSessionLocal() as db:
        existing = (await db.execute(select(Video).where(Video.title == TITLE))).scalars().first()
        if existing:
            sys.exit(f"Already registered as {existing.id}")

    video_id = uuid.uuid4()
    dest = settings.videos_dir / f"{video_id}_artrium.mp4"
    shutil.copy2(SRC, dest)
    width, height = await probe_video_dimensions(dest)
    duration = await probe_video_duration(dest)
    await make_video_thumbnail(dest, settings.videos_dir / f"{video_id}_thumb.jpg")

    async with AsyncSessionLocal() as db:
        db.add(Video(
            id=video_id,
            workflow="merge",
            status="done",
            filename=dest.name,
            filepath=str(dest.relative_to(settings.storage_dir)),
            width=width,
            height=height,
            fps=24,
            frame_count=round(duration * 24) if duration else None,
            n_images=len(chain()),
            image_ids=[uuid.UUID(i) for i in SERIES_IDS],
            title=TITLE,
            notes=("AR video for creAtIva AI Art Book Vol. 11. MiniMax H3 cloud, 2K 9:16. "
                   "Chain of 10 loops (first=last frame) + 9 transitions; every seam lands on an "
                   "original image. Trigger image suggestion: 01 The Leap. "
                   "Sources: storage/deliveries/Existential_Echoes_creAtIva_video/clips/"),
            created_at=datetime.now(timezone.utc),
        ))
        await db.commit()
    print(video_id, dest, width, height, duration)


asyncio.run(main())
